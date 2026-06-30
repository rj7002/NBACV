#!/usr/bin/env python3
"""
Fetch frames around shot events using pbpstats API + stats.nba.com video clips.

Usage:
    # All shots by a player
    python3 fetch_pbpstats_frames.py --entity-type Player --entity-id 203999

    # Team shots, 3-pointers only
    python3 fetch_pbpstats_frames.py --entity-type Team --entity-id 1610612737 --shot-value 3

    # Filter by distance, period, etc.
    python3 fetch_pbpstats_frames.py --entity-type Player --entity-id 203999 \
        --shot-distance-gte 20 --period-equals 4 --window 3.0

Output:
    frames/<gid>_<event_num>_<made|missed>/
        frame_0000.jpg  ...  frame_NNNN.jpg
"""
import argparse
import os
import random
import re
import tempfile
import time
from pathlib import Path

import cv2
import easyocr
import numpy as np
import requests
from curl_cffi import requests as cf_requests

# Lazy-loaded so the model only downloads once per run
_ocr_reader: easyocr.Reader | None = None

def _get_reader() -> easyocr.Reader:
    global _ocr_reader
    if _ocr_reader is None:
        _ocr_reader = easyocr.Reader(["en"], gpu=False, verbose=False)
    return _ocr_reader

# ── HTTP sessions ─────────────────────────────────────────────────────────────

_cf = cf_requests.Session()

_NBA_HEADERS = {
    "Host": "stats.nba.com",
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/plain, */*",
    "Referer": "https://stats.nba.com/",
    "x-nba-stats-origin": "stats",
    "x-nba-stats-token": "true",
}

PBPSTATS_BASE = "https://api.pbpstats.com"

# ── pbpstats ──────────────────────────────────────────────────────────────────

def fetch_shots_pbpstats(args) -> list[dict]:
    params = {
        "Season": args.season,
        "SeasonType": args.season_type,
        "EntityType": args.entity_type,
        "EntityId": args.entity_id,
    }
    # Optional filters
    for attr, key in [
        ("shot_value", "ShotValue"),
        ("shot_distance_gte", "ShotDistanceGte"),
        ("shot_distance_lte", "ShotDistanceLte"),
        ("period_equals", "PeriodEquals"),
        ("period_gte", "PeriodGte"),
        ("period_lte", "PeriodLte"),
        ("shot_time_gte", "ShotTimeGte"),
        ("shot_time_lte", "ShotTimeLte"),
        ("assisted", "Assisted"),
        ("blocked", "Blocked"),
    ]:
        val = getattr(args, attr.replace("-", "_"), None)
        if val is not None:
            params[key] = val

    url = f"{PBPSTATS_BASE}/get-shots/nba"
    print(f"Querying pbpstats: {url}")
    print(f"  params: {params}")
    r = requests.get(url, params=params, timeout=120)
    r.raise_for_status()
    shots = r.json().get("results", [])
    print(f"  → {len(shots)} shots returned")
    return shots


# ── stats.nba.com video ───────────────────────────────────────────────────────

def fetch_clip_url(game_id: str, event_id: int, quality: str = "large") -> str | None:
    field_map = {"small": "surl", "medium": "murl", "large": "lurl"}
    url = (
        f"https://stats.nba.com/stats/videoeventsasset"
        f"?GameID={game_id}&GameEventID={event_id}"
    )
    try:
        r = _cf.get(url, headers=_NBA_HEADERS, impersonate="chrome110", timeout=15)
        if r.status_code != 200:
            return None
        video_urls = r.json().get("resultSets", {}).get("Meta", {}).get("videoUrls", [])
        if not video_urls:
            return None
        field = field_map[quality]
        return video_urls[0].get(field) or video_urls[0].get("lurl")
    except (OSError, ValueError) as e:
        print(f"    clip URL fetch error: {e}")
        return None


def download_clip(url: str) -> str:
    r = _cf.get(
        url,
        impersonate="chrome110",
        headers={"Referer": "https://www.nba.com/"},
        timeout=120,
    )
    r.raise_for_status()
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
        tmp.write(r.content)
        return tmp.name


# ── clock OCR ─────────────────────────────────────────────────────────────────

def read_clock_from_frame(frame: np.ndarray) -> float | None:
    """
    OCR the game clock from a broadcast frame and return seconds remaining.

    The clock (MM:SS or M:SS) sits in the scoreboard overlay, typically at
    the top-center of the frame. We crop a generous band there and scan
    every text result for a time-looking string.
    """
    h, w = frame.shape[:2]
    # Bottom-right where the scoreboard lives (~bottom 20% of frame, right 50%)
    crop = frame[int(h * 0.80) : h, int(w * 0.50) : w]

    # Upscale for better OCR accuracy on small digits
    crop = cv2.resize(crop, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)

    results = _get_reader().readtext(crop, detail=0)
    for text in results:
        # colon or period separator: "2:54" or "2.54"
        m = re.search(r"(\d{1,2})[.:·](\d{2})", text)
        if m:
            minutes, seconds = int(m.group(1)), int(m.group(2))
            if seconds < 60:
                return float(minutes * 60 + seconds)
    return None


def read_clock_at_clip_start(clip_path: str, max_frames: int = 5) -> float | None:
    """Try the first few frames until we get a clean clock read."""
    cap = cv2.VideoCapture(clip_path)
    clock = None
    for _ in range(max_frames):
        ok, frame = cap.read()
        if not ok:
            break
        clock = read_clock_from_frame(frame)
        if clock is not None:
            break
    cap.release()
    return clock


# ── frame extraction ──────────────────────────────────────────────────────────

def extract_frames_around_shot(
    clip_path: str,
    out_dir: str,
    stem: str,
    window_sec: float,
    target_fps: float,
    shot_offset_sec: float | None = None,
) -> int:
    """
    Extract frames from ±window_sec around the shot moment.

    shot_offset_sec: seconds into the clip where the shot occurs,
    derived from OCR clock at clip start minus shot_time from pbpstats.
    Falls back to the clip midpoint if OCR failed.
    """
    cap = cv2.VideoCapture(clip_path)
    clip_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration_sec = total_frames / clip_fps

    shot_sec = shot_offset_sec if shot_offset_sec is not None else duration_sec / 2.0
    shot_sec = max(0.0, min(shot_sec, duration_sec))
    start_sec = max(0.0, shot_sec - window_sec)
    end_sec = start_sec + 3

    step = max(1, round(clip_fps / target_fps))
    start_frame = int(start_sec * clip_fps)
    end_frame = int(end_sec * clip_fps)

    os.makedirs(out_dir, exist_ok=True)
    saved = 0
    frame_num = start_frame
    while frame_num <= end_frame:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
        ok, frame = cap.read()
        if ok:
            cv2.imwrite(
                os.path.join(out_dir, f"{stem}_f{saved:04d}.jpg"),
                frame,
                [cv2.IMWRITE_JPEG_QUALITY, 95],
            )
            saved += 1
        frame_num += step

    cap.release()
    return saved


# ── main ──────────────────────────────────────────────────────────────────────

def run(args):
    shots = fetch_shots_pbpstats(args)

    # Keep made shots only
    shots = [s for s in shots if s.get("made")]

    MIDRANGE = {"ShortMidRange", "LongMidRange"}
    at_rim  = [s for s in shots if s.get("shot_type") == "AtRim"]
    jumpers = [s for s in shots if s.get("shot_type") in MIDRANGE]
    random.shuffle(at_rim)
    random.shuffle(jumpers)

    sampled = at_rim[: args.at_rim_count] + jumpers[: args.jump_shot_count]
    random.shuffle(sampled)
    shots = sampled

    print(f"{len(shots)} made shots to process  ({min(len(at_rim), args.at_rim_count)} at-rim, {min(len(jumpers), args.jump_shot_count)} jumpers)")

    out_root = Path(args.out)
    total_frames = 0
    skipped = 0

    for i, shot in enumerate(shots, 1):
        gid = shot.get("gid", "")
        event_num = shot.get("event_num")
        player = shot.get("player", "?")
        shot_type = shot.get("shot_type", "")
        distance = shot.get("shot_distance", "?")

        shot_time = shot.get("shot_time")  # seconds remaining in period at shot

        print(f"\n[{i}/{len(shots)}] {player} {distance}ft {shot_type}  shot_time={shot_time}s remaining")

        clip_url = fetch_clip_url(gid, event_num, quality=args.quality)
        if not clip_url:
            print("  → no video, skipping")
            skipped += 1
            continue

        try:
            clip_path = download_clip(clip_url)
        except OSError as e:
            print(f"  → download failed: {e}")
            skipped += 1
            continue

        # OCR the clock from the first frame to find where we are in the period
        clock_at_start = read_clock_at_clip_start(clip_path)
        if clock_at_start is not None and shot_time is not None:
            shot_offset_sec = float(clock_at_start - shot_time)-1
            print(f"  clock at clip start: {clock_at_start:.0f}s  →  shot at +{shot_offset_sec:.1f}s into clip")
        else:
            print(f"  clock OCR failed — skipping")
            os.unlink(clip_path)
            skipped += 1
            continue

        stem = f"{gid}_{event_num}"
        out_dir = str(out_root / stem)
        n = extract_frames_around_shot(
            clip_path, out_dir, stem, args.window, args.fps, shot_offset_sec
        )
        os.unlink(clip_path)
        print(f"  → {n} frames → {out_dir}")
        total_frames += n

        # Be polite to stats.nba.com
        if i < len(shots):
            time.sleep(args.delay)

    print(f"\nDone. {total_frames} frames saved, {skipped} shots skipped (no video).")


def main():
    ap = argparse.ArgumentParser(
        description="Fetch shot frames via pbpstats + stats.nba.com"
    )
    # pbpstats required
    ap.add_argument("--entity-type", default="Player",
                    choices=["Player", "Team", "Opponent"])
    ap.add_argument("--entity-id", required=True,
                    help="Player, team, or lineup ID")
    ap.add_argument("--season", default="2024-25")
    ap.add_argument("--season-type", default="Regular Season",
                    choices=["Regular Season", "Playoffs", "PlayIn", "All",
                             "Regular+Season", "Play+In"])
    # pbpstats optional filters
    ap.add_argument("--shot-value", type=int, choices=[2, 3],
                    help="2 or 3 point shots only")
    ap.add_argument("--shot-distance-gte", type=int)
    ap.add_argument("--shot-distance-lte", type=int)
    ap.add_argument("--period-equals", type=int)
    ap.add_argument("--period-gte", type=int)
    ap.add_argument("--period-lte", type=int)
    ap.add_argument("--shot-time-gte", type=int,
                    help="Min seconds remaining in period")
    ap.add_argument("--shot-time-lte", type=int,
                    help="Max seconds remaining in period")
    ap.add_argument("--assisted", type=lambda x: x.lower() == "true")
    ap.add_argument("--blocked", type=lambda x: x.lower() == "true")
    # output / behaviour
    ap.add_argument("--quality", choices=["small", "medium", "large"],
                    default="large")
    ap.add_argument("--window", type=float, default=2.0,
                    help="Seconds before/after shot midpoint to extract (default 2.0)")
    ap.add_argument("--fps", type=float, default=10.0,
                    help="Target frames per second to save (default 10)")
    ap.add_argument("--at-rim-count", type=int, default=150,
                    help="Number of AtRim (layup/dunk) clips to fetch (default 150)")
    ap.add_argument("--jump-shot-count", type=int, default=50,
                    help="Number of jump-shot clips to fetch (default 50)")
    ap.add_argument("--out", default="shot_frames",
                    help="Output root directory")
    ap.add_argument("--delay", type=float, default=0.5,
                    help="Seconds between clip requests (default 0.5)")
    args = ap.parse_args()
    run(args)


if __name__ == "__main__":
    main()
