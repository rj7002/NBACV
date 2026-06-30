#!/usr/bin/env python3.12
"""
Extract frames from all MP4s in raw/ and save to dataset/frames/.

Usage:
    python3.12 extract_frames.py
    python3.12 extract_frames.py --fps 24 --workers 16 --raw raw/ --out dataset/frames
"""
import argparse
import os
from concurrent.futures import ThreadPoolExecutor, as_completed

import cv2


def extract_frames(clip_path, out_dir, stem, target_fps):
    cap = cv2.VideoCapture(clip_path)
    clip_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    saved = 0
    if total > 0:
        step = max(1, round(clip_fps / target_fps))
        frame_num = 0
        saved_idx = 0
        while frame_num < total:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
            ok, frame = cap.read()
            if ok:
                cv2.imwrite(
                    os.path.join(out_dir, f"{stem}_f{saved_idx:04d}.jpg"),
                    frame,
                    [cv2.IMWRITE_JPEG_QUALITY, 95],
                )
                saved += 1
                saved_idx += 1
            frame_num += step
    cap.release()
    return saved


def process(clip_path, out_dir, idx, total, fps):
    stem = os.path.splitext(os.path.basename(clip_path))[0]
    n = extract_frames(clip_path, out_dir, stem, fps)
    print(f"  [{idx}/{total}] {stem[:16]}... → {n} frames")
    return n


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="raw", help="Folder of MP4 files (default: raw/)")
    ap.add_argument("--out", default="dataset/frames", help="Output folder (default: dataset/frames)")
    ap.add_argument("--fps", type=float, default=10.0, help="Frames per second to extract (default: 10)")
    ap.add_argument("--workers", type=int, default=8, help="Parallel workers (default: 8)")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)

    clips = [
        os.path.join(args.raw, f)
        for f in os.listdir(args.raw)
        if f.endswith(".mp4")
    ]
    total = len(clips)
    print(f"Found {total} clips in {args.raw}/\n")

    total_frames = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futures = {
            ex.submit(process, clip, args.out, i + 1, total, args.fps): clip
            for i, clip in enumerate(clips)
        }
        for fut in as_completed(futures):
            try:
                total_frames += fut.result()
            except Exception as e:
                print(f"  error: {e}")

    print(f"\nDone. {total_frames} frames saved to {args.out}/")
