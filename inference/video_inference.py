"""Run local YOLO11x model on a video and save per-frame predictions.

Usage:
    python video_inference.py path/to/video.mp4 [--stride 5] [--out predictions.json] [--annotate out.mp4] [--batch 32] [--imgsz 416]
"""
import argparse
import json
import subprocess
import tempfile
import threading
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

MODEL_PATH = Path(__file__).parent / "yolo_runs" / "shooting_yolo11m" / "weights" / "best.pt"

CLASS_COLORS = {
    "NBA-Shooting":     (255, 255, 255),
    "ball":             (0, 165, 255),
    "player":           (0, 255, 0),
    "referee":          (0, 255, 255),
    "rim":              (0, 0, 255),
    "shooter":          (255, 255, 0),
    "number":           (255, 0, 255),
    "player-layup-dunk":(0, 128, 255),
}
DEFAULT_COLOR = (255, 255, 255)


def download(url):
    from curl_cffi import requests
    print(f"Downloading {url} ...")
    r = requests.get(url, impersonate="chrome", headers={"Referer": "https://www.nba.com/"})
    r.raise_for_status()
    tmp = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
    tmp.write(r.content)
    tmp.close()
    print(f"Downloaded {len(r.content) / 1e6:.1f} MB to {tmp.name}")
    return tmp.name


def read_frames_ffmpeg(video_path: str, stride: int, width: int, height: int) -> dict[int, np.ndarray]:
    """Extract every Nth frame via ffmpeg pipe — much faster than cv2 seeking."""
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


def annotate_frame(frame, preds):
    for p in preds:
        x1 = int(p["x"] - p["width"] / 2)
        y1 = int(p["y"] - p["height"] / 2)
        x2 = int(p["x"] + p["width"] / 2)
        y2 = int(p["y"] + p["height"] / 2)
        color = CLASS_COLORS.get(p["class"], DEFAULT_COLOR)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, f"{p['class']} {p['confidence']:.2f}",
                    (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    return frame


def run(video_path, stride, out_path, annotate_path, batch_size, imgsz):
    if video_path.startswith("http"):
        video_path = download(video_path)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise SystemExit(f"Could not open {video_path}")
    fps    = cap.get(cv2.CAP_PROP_FPS)
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    # ── extract frames via ffmpeg (single fast sequential pipe) ─────────────
    print(f"Extracting frames with ffmpeg (stride={stride}, ~{total // stride} frames)...")
    frames_dict = read_frames_ffmpeg(video_path, stride, width, height)
    ordered_idxs = sorted(frames_dict.keys())
    print(f"Got {len(ordered_idxs)} frames. Running YOLO (batch={batch_size}, imgsz={imgsz}, fp16)...")

    # ── batch YOLO inference with FP16 ───────────────────────────────────────
    model = YOLO(str(MODEL_PATH))
    results_map: dict[int, list] = {}

    for i in range(0, len(ordered_idxs), batch_size):
        batch_idxs  = ordered_idxs[i:i + batch_size]
        batch_frames = [frames_dict[idx] for idx in batch_idxs]
        yolo_results = model(batch_frames, imgsz=imgsz, half=True, verbose=False)
        for idx, res in zip(batch_idxs, yolo_results):
            preds = []
            if res.boxes is not None:
                for box in res.boxes:
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    preds.append({
                        "class":      model.names[int(box.cls)],
                        "confidence": float(box.conf),
                        "x": (x1 + x2) / 2,
                        "y": (y1 + y2) / 2,
                        "width":  x2 - x1,
                        "height": y2 - y1,
                    })
            results_map[idx] = preds
        done = min(i + batch_size, len(ordered_idxs))
        print(f"  [{done}/{len(ordered_idxs)}] batches processed")

    # ── write JSON + annotated video in parallel ─────────────────────────────
    results_json = [
        {"frame": idx, "time_sec": idx / fps, "predictions": results_map[idx]}
        for idx in ordered_idxs
    ]

    def write_video():
        if not annotate_path:
            return
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(annotate_path, fourcc, fps / stride, (width, height))
        for idx in ordered_idxs:
            writer.write(annotate_frame(frames_dict[idx].copy(), results_map[idx]))
        writer.release()
        print(f"Annotated video → {annotate_path}")

    vt = threading.Thread(target=write_video)
    vt.start()

    with open(out_path, "w") as f:
        json.dump(results_json, f, indent=2)
    print(f"Saved {len(results_json)} frames → {out_path}")

    vt.join()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--stride",  type=int, default=5,   help="process every Nth frame")
    ap.add_argument("--out",     default="predictions.json")
    ap.add_argument("--annotate", default=None,          help="optional annotated output video path")
    ap.add_argument("--batch",   type=int, default=32,   help="YOLO inference batch size")
    ap.add_argument("--imgsz",   type=int, default=416,  help="inference image size")
    args = ap.parse_args()
    run(args.video, args.stride, args.out, args.annotate, args.batch, args.imgsz)
