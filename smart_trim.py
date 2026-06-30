"""
Smart trim NBA silhouette clips using YOLO player detection.
Cuts start (zoom-in intros) and end (closeup reveals) where no players detected.

Usage:
    python smart_trim.py input.mp4 [--out trimmed.mp4] [--stride 3] [--conf 0.3] [--model yolo11x.pt]
"""
import argparse
import subprocess
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

PLAYER_CLASSES = {"player", "shooter"}
_weights_dir = Path(__file__).parent / "yolo_runs" / "basketball_yolo11n" / "weights"
DEFAULT_MODEL = _weights_dir / "best.onnx" if (_weights_dir / "best.onnx").exists() else _weights_dir / "best.pt"


def get_video_info(path: str):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return fps, width, height, total


def extract_frames_ffmpeg(video_path: str, stride: int, width: int, height: int) -> dict[int, np.ndarray]:
    select_filter = f"select=not(mod(n\\,{stride})),setpts=N/FRAME_RATE/TB"
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error",
        "-i", video_path,
        "-vf", select_filter,
        "-vsync", "vfr",
        "-f", "rawvideo",
        "-pix_fmt", "bgr24",
        "pipe:1",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    frame_bytes = width * height * 3
    frames = {}
    frame_num = 0
    while True:
        raw = proc.stdout.read(frame_bytes)
        if len(raw) < frame_bytes:
            break
        arr = np.frombuffer(raw, dtype=np.uint8).reshape((height, width, 3)).copy()
        frames[frame_num * stride] = arr
        frame_num += 1
    proc.wait()
    return frames


def detect_player_frames(video_path: str, model_path: str, stride: int, conf: float, batch: int, imgsz: int):
    fps, width, height, total = get_video_info(video_path)
    print(f"Video: {total} frames @ {fps:.1f}fps, {width}x{height}")

    print(f"Extracting frames (stride={stride}, ~{total // stride} frames)...")
    frames = extract_frames_ffmpeg(video_path, stride, width, height)
    ordered = sorted(frames.keys())

    print(f"Running YOLO on {len(ordered)} frames...")
    model = YOLO(str(model_path))

    player_detected = {}  # frame_idx -> bool
    for i in range(0, len(ordered), batch):
        batch_idxs = ordered[i:i + batch]
        batch_frames = [frames[idx] for idx in batch_idxs]
        results = model(batch_frames, imgsz=imgsz, conf=conf, verbose=False)
        for idx, res in zip(batch_idxs, results):
            has_player = False
            if res.boxes is not None:
                for box in res.boxes:
                    cls_name = model.names[int(box.cls)]
                    if cls_name in PLAYER_CLASSES:
                        has_player = True
                        break
            player_detected[idx] = has_player
        print(f"  [{min(i + batch, len(ordered))}/{len(ordered)}] done")

    return fps, total, ordered, player_detected


def find_trim_points(ordered: list[int], player_detected: dict[int, bool], fps: float, min_run: int = 3):
    """
    Find first and last frame where players appear, requiring at least
    min_run consecutive detected frames to avoid false positives.
    """
    n = len(ordered)

    # Find first stable player detection (min_run consecutive hits)
    first_frame = None
    for i in range(n - min_run + 1):
        if all(player_detected.get(ordered[i + j], False) for j in range(min_run)):
            first_frame = ordered[i]
            break

    # Find last stable player detection (scan backwards)
    last_frame = None
    for i in range(n - 1, min_run - 2, -1):
        if all(player_detected.get(ordered[i - j], False) for j in range(min_run)):
            last_frame = ordered[i]
            break

    return first_frame, last_frame


def trim_video(input_path: str, out_path: str, start_frame: int, end_frame: int, fps: float):
    start_sec = start_frame / fps
    end_sec = end_frame / fps
    duration = end_sec - start_sec
    print(f"Trimming: {start_sec:.2f}s → {end_sec:.2f}s (duration: {duration:.2f}s)")
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error",
        "-i", input_path,
        "-ss", str(start_sec),
        "-t", str(duration),
        "-c", "copy",
        "-y", out_path,
    ]
    subprocess.run(cmd, check=True)
    print(f"Saved → {out_path}")


def run(video_path, out_path, model_path, stride, conf, batch, imgsz, min_run):
    fps, total, ordered, player_detected = detect_player_frames(
        video_path, model_path, stride, conf, batch, imgsz
    )

    detected_count = sum(player_detected.values())
    print(f"\nPlayer detected in {detected_count}/{len(ordered)} sampled frames")

    first_frame, last_frame = find_trim_points(ordered, player_detected, fps, min_run)

    if first_frame is None or last_frame is None:
        print("WARNING: Could not find stable player detection. Keeping original clip.")
        first_frame = 0
        last_frame = total - 1

    print(f"Trim window: frame {first_frame} ({first_frame/fps:.2f}s) → frame {last_frame} ({last_frame/fps:.2f}s)")

    if not out_path:
        p = Path(video_path)
        out_path = str(p.parent / f"{p.stem}_trimmed{p.suffix}")

    trim_video(video_path, out_path, first_frame, last_frame, fps)
    return out_path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--out", default=None, help="output path (default: input_trimmed.mp4)")
    ap.add_argument("--model", default=str(DEFAULT_MODEL))
    ap.add_argument("--stride", type=int, default=10, help="check every Nth frame")
    ap.add_argument("--conf", type=float, default=0.70, help="detection confidence threshold")
    ap.add_argument("--batch", type=int, default=25)
    ap.add_argument("--imgsz", type=int, default=320)
    ap.add_argument("--min-run", type=int, default=3, help="min consecutive detections to confirm player presence")
    args = ap.parse_args()

    run(args.video, args.out, args.model, args.stride, args.conf, args.batch, args.imgsz, args.min_run)
