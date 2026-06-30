"""
NBA tracking pipeline.

Detection:  Local YOLO11x model (MPS/GPU) — fast, runs offline
Teams:      SigLIP embeddings + UMAP + K-means via sports.TeamClassifier
            Locked on first frame, never re-evaluated per-frame
Tracking:   ByteTrack for persistent player IDs
Court:      Roboflow keypoint model (serverless), auto homography

Jersey number OCR is intentionally omitted — SmolVLM2 is too slow on CPU.
Players are labelled by tracker ID and team color.

Usage:
    python3 tracking_pipeline.py clip.mp4 --out tracked.mp4
    python3 tracking_pipeline.py "https://videos.nba.com/..." --out tracked.mp4
    python3 tracking_pipeline.py clip.mp4 --team-names "SA Spurs,NY Knicks"
"""
import argparse
import json
import os
import tempfile
from pathlib import Path

import cv2
import numpy as np
import supervision as sv
from inference_sdk import InferenceHTTPClient
from sports import ConsecutiveValueTracker, TeamClassifier, ViewTransformer
from sports.basketball import (
    CourtConfiguration,
    League,
    ShotEventTracker,
    draw_court,
    draw_points_on_court,
)
from ultralytics import YOLO

# ── Local YOLO11x model ───────────────────────────────────────────────────────

_MODEL_PATH = Path(__file__).parent / "yolo_runs" / "basketball_yolo11x" / "weights" / "best.pt"
_yolo = YOLO(str(_MODEL_PATH))

PLAYER_CONF       = 0.4
COURT_ANCHOR_CONF = 0.5

# Court keypoint model still uses Roboflow (no local equivalent)
API_KEY      = "Pr4Lbs5tc7g7CwWZMfCe"
COURT_MODEL  = "basketball-court-detection-2/14"
PLAYER_CLIENT = InferenceHTTPClient(
    api_url="https://serverless.roboflow.com",
    api_key=API_KEY,
)

PLAYER_CLASSES = {"player", "shooter"}
BALL_CLASS     = "ball"
RIM_CLASS      = "rim"
REFEREE_CLASS  = "referee"

TEAM_COLORS_HEX = ["#ff8c00", "#1e90ff"]   # orange / blue


# ── helpers ───────────────────────────────────────────────────────────────────

def infer_frame(frame: np.ndarray):
    """Run local YOLO11x and return (all_detections, class_name_list)."""
    result = _yolo(frame, conf=PLAYER_CONF, verbose=False)[0]
    if result.boxes is None or len(result.boxes) == 0:
        return sv.Detections.empty(), []

    xyxy, confs, class_ids, names = [], [], [], []
    for box in result.boxes:
        cls_name = _yolo.names[int(box.cls)]
        xyxy.append(box.xyxy[0].tolist())
        confs.append(float(box.conf))
        class_ids.append(int(box.cls))
        names.append(cls_name)

    dets = sv.Detections(
        xyxy=np.array(xyxy, np.float32),
        confidence=np.array(confs, np.float32),
        class_id=np.array(class_ids, int),
        data={"class_name": np.array(names)},
    )
    return dets, names


def infer_court(frame: np.ndarray):
    """Run court keypoint model, return sv.KeyPoints."""
    result = PLAYER_CLIENT.infer(frame, model_id=COURT_MODEL)
    return sv.KeyPoints.from_inference(result)


def download(url: str) -> str:
    from curl_cffi import requests as cf
    print(f"Downloading {url} ...")
    r = cf.get(url, impersonate="chrome", headers={"Referer": "https://www.nba.com/"})
    r.raise_for_status()
    tmp = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
    tmp.write(r.content)
    tmp.close()
    print(f"  {len(r.content)/1e6:.1f} MB → {tmp.name}")
    return tmp.name


# ── main ──────────────────────────────────────────────────────────────────────

def run(args):
    video_path = args.video
    if video_path.startswith("http"):
        video_path = download(video_path)

    video_info = sv.VideoInfo.from_video_path(video_path)
    team_names = args.team_names.split(",") if args.team_names else ["Team A", "Team B"]
    court_config = CourtConfiguration(league=League.NBA)

    # ── calibrate TeamClassifier on crops from first ~10 sampled frames ──
    print("Collecting crops for team classifier...")
    calib_crops = []
    for frame in sv.get_video_frames_generator(video_path, stride=30):
        dets, names = infer_frame(frame)
        player_mask = np.array([n in PLAYER_CLASSES for n in names])
        player_dets = dets[player_mask]
        boxes = sv.scale_boxes(xyxy=player_dets.xyxy, factor=0.4)
        for box in boxes:
            calib_crops.append(sv.crop_image(frame, box))
        if len(calib_crops) >= 80:
            break
    print(f"  {len(calib_crops)} crops — fitting SigLIP + UMAP + K-means...")
    team_clf = TeamClassifier(device="cpu")
    team_clf.fit(calib_crops)
    print("  team classifier ready")

    # ── annotators ──
    team_colors = sv.ColorPalette.from_hex(TEAM_COLORS_HEX)
    box_ann = sv.BoxAnnotator(color=team_colors, thickness=2,
                              color_lookup=sv.ColorLookup.INDEX)
    label_ann = sv.LabelAnnotator(color=team_colors, text_color=sv.Color.WHITE,
                                  text_position=sv.Position.BOTTOM_CENTER,
                                  color_lookup=sv.ColorLookup.INDEX)

    # ── trackers ──
    tracker = sv.ByteTrack(frame_rate=int(video_info.fps))
    shot_tracker = ShotEventTracker(
        reset_time_frames=int(video_info.fps * 1.7),
        minimum_frames_between_starts=int(video_info.fps * 0.5),
        cooldown_frames_after_made=int(video_info.fps * 0.5),
    )

    shot_events = []
    court_positions = []

    VOTES_TO_LOCK = 8   # crops needed before committing a player to a team

    # tracker_id -> team (0/1), set once all votes are in, never changed after
    tid_to_team: dict = {}
    # tracker_id -> [votes_for_team_0, votes_for_team_1]
    tid_votes: dict = {}
    # tracker_id -> stable display label e.g. "S1", "N3"
    team_slot_counter = {0: 0, 1: 0}
    tid_to_label: dict = {}

    def callback(frame: np.ndarray, frame_idx: int) -> np.ndarray:
        all_dets, all_names = infer_frame(frame)

        # ── filter to players only ──
        if len(all_dets) == 0:
            return frame
        player_mask = np.array([n in PLAYER_CLASSES for n in all_names])
        player_dets = all_dets[player_mask]

        # ── NMS to collapse duplicates ──
        if len(player_dets) > 0:
            player_dets = player_dets.with_nms(threshold=0.5, class_agnostic=True)

        player_dets = tracker.update_with_detections(player_dets)

        # ── assign teams with voting — lock only after VOTES_TO_LOCK crops ──
        locked_counts = {0: sum(1 for t in tid_to_team.values() if t == 0),
                         1: sum(1 for t in tid_to_team.values() if t == 1)}
        team_ids_list = []
        for i, tid in enumerate(player_dets.tracker_id):
            tid = int(tid)
            if tid in tid_to_team:
                # already locked
                team_ids_list.append(tid_to_team[tid])
                continue

            # accumulate a vote from this frame's crop
            crop = sv.crop_image(frame, sv.scale_boxes(xyxy=player_dets.xyxy[i:i+1], factor=0.4)[0])
            vote = int(team_clf.predict([crop])[0])
            votes = tid_votes.setdefault(tid, [0, 0])
            votes[vote] += 1
            total_votes = sum(votes)

            # check if count-gate forces the team (other side already has 5 locked)
            if locked_counts[0] >= 5:
                forced = 1
            elif locked_counts[1] >= 5:
                forced = 0
            else:
                forced = None

            if forced is not None or total_votes >= VOTES_TO_LOCK:
                # lock now
                team = forced if forced is not None else (0 if votes[0] >= votes[1] else 1)
                tid_to_team[tid] = team
                locked_counts[team] += 1
                slot = team_slot_counter[team]
                team_slot_counter[team] += 1
                prefix = team_names[team][0].upper() if team < len(team_names) else "?"
                tid_to_label[tid] = f"{prefix}{slot + 1}"
                team_ids_list.append(team)
            else:
                # not locked yet — use current majority as provisional
                provisional = 0 if votes[0] >= votes[1] else 1
                team_ids_list.append(provisional)

        team_ids = np.array(team_ids_list, dtype=int)

        # ── cap to 5 per team (highest confidence first) ──
        final_mask = np.zeros(len(player_dets), dtype=bool)
        for t in (0, 1):
            t_idx = np.where(team_ids == t)[0]
            if len(t_idx) > 5:
                confs = player_dets.confidence[t_idx] if player_dets.confidence is not None \
                    else np.ones(len(t_idx))
                t_idx = t_idx[np.argsort(confs)[::-1][:5]]
            final_mask[t_idx] = True
        player_dets = player_dets[final_mask]
        team_ids    = team_ids[final_mask]

        # shot events (your workflow has "shooter" class for jump shots)
        has_jump   = "shooter" in all_names
        has_layup  = False
        has_basket = False
        events = shot_tracker.update(
            frame_index=frame_idx,
            has_jump_shot=has_jump,
            has_layup_dunk=has_layup,
            has_ball_in_basket=has_basket,
        )
        for e in (events or []):
            shot_events.append({"frame": frame_idx, "event": str(e)})
            print(f"  SHOT frame {frame_idx}: {e}")

        # court homography (every 15 frames to save API calls)
        if frame_idx % 15 == 0 and len(player_dets) > 0:
            try:
                kp = infer_court(frame)
                lm_mask = kp.confidence[0] > COURT_ANCHOR_CONF
                if np.count_nonzero(lm_mask) >= 4:
                    transformer = ViewTransformer(
                        source=kp[:, lm_mask].xy[0],
                        target=np.array(court_config.vertices)[lm_mask],
                    )
                    feet_xy = transformer.transform_points(
                        player_dets.get_anchors_coordinates(sv.Position.BOTTOM_CENTER))
                    court_positions.append({
                        "frame": frame_idx,
                        "teams": team_ids.tolist(),
                        "court_xy": feet_xy.tolist(),
                        "tracker_ids": player_dets.tracker_id.tolist(),
                    })
            except Exception:
                pass

        labels = [
            tid_to_label.get(int(tid), "?")
            for tid in player_dets.tracker_id
        ]

        annotated = frame.copy()
        annotated = box_ann.annotate(annotated, player_dets,
                                     custom_color_lookup=team_ids)
        annotated = label_ann.annotate(annotated, player_dets, labels=labels,
                                       custom_color_lookup=team_ids)
        n = len(player_dets)
        print(f"frame {frame_idx}/{video_info.total_frames}: {n} players")
        return annotated

    print(f"Processing {video_info.total_frames} frames...")
    sv.process_video(source_path=video_path, target_path=args.out, callback=callback)

    with open(args.events, "w") as f:
        json.dump(shot_events, f, indent=2)
    with open(args.court_data, "w") as f:
        json.dump(court_positions, f, indent=2)

    print(f"\nDone.")
    print(f"  Video  → {args.out}")
    print(f"  Shots  → {args.events} ({len(shot_events)} events)")
    print(f"  Court  → {args.court_data} ({len(court_positions)} frames)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("video", help="Local path or NBA video URL")
    ap.add_argument("--out", default="tracked.mp4")
    ap.add_argument("--events", default="shot_events.json")
    ap.add_argument("--court-data", default="court_positions.json")
    ap.add_argument("--team-names", default=None,
                    help="Comma-separated team names e.g. 'SA Spurs,NY Knicks'")
    args = ap.parse_args()
    run(args)
