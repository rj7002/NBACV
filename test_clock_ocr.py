#!/usr/bin/env python3
"""
Test clock OCR on the first frame of a real NBA clip.

Fetches one shot from pbpstats, downloads the clip, saves the first frame,
runs easyocr over it, and saves an annotated image showing every detected
text box so you can see exactly where the clock is.

Usage:
    python3.12 test_clock_ocr.py
    python3.12 test_clock_ocr.py --entity-id 201939   # specific player
"""
import argparse
import re
import tempfile

import cv2
import easyocr
import numpy as np
import requests
from curl_cffi import requests as cf_requests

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

_cf = cf_requests.Session()


def fetch_one_shot(entity_type, entity_id, season):
    r = requests.get(
        "https://api.pbpstats.com/get-shots/nba",
        params={
            "Season": season,
            "SeasonType": "Regular Season",
            "EntityType": entity_type,
            "EntityId": entity_id,
        },
        timeout=30,
    )
    r.raise_for_status()
    shots = [s for s in r.json().get("results", []) if s.get("made")]
    if not shots:
        raise RuntimeError("No made shots found")
    return shots[0]


def fetch_clip_url(gid, event_num):
    url = (
        f"https://stats.nba.com/stats/videoeventsasset"
        f"?GameID={gid}&GameEventID={event_num}"
    )
    r = _cf.get(url, headers=_NBA_HEADERS, impersonate="chrome110", timeout=15)
    r.raise_for_status()
    video_urls = r.json().get("resultSets", {}).get("Meta", {}).get("videoUrls", [])
    if not video_urls:
        return None
    return video_urls[0].get("lurl") or video_urls[0].get("murl")


def download_first_frame(clip_url) -> np.ndarray:
    r = _cf.get(
        clip_url,
        impersonate="chrome110",
        headers={"Referer": "https://www.nba.com/"},
        timeout=120,
    )
    r.raise_for_status()
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
        tmp.write(r.content)
        tmp_path = tmp.name

    cap = cv2.VideoCapture(tmp_path)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError("Could not read first frame from clip")
    return frame


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--entity-type", default="Team")
    ap.add_argument("--entity-id", default="1610612744")
    ap.add_argument("--season", default="2024-25")
    args = ap.parse_args()

    print("Fetching one shot from pbpstats...")
    shot = fetch_one_shot(args.entity_type, args.entity_id, args.season)
    gid = shot["gid"]
    event_num = shot["event_num"]
    shot_time = shot.get("shot_time")
    print(f"  {shot['player']}  gid={gid}  event={event_num}  shot_time={shot_time}s remaining")

    print("Fetching clip URL...")
    clip_url = fetch_clip_url(gid, event_num)
    if not clip_url:
        print("No clip URL found.")
        return
    print(f"  {clip_url}")

    print("Downloading clip and reading first frame...")
    frame = download_first_frame(clip_url)
    cv2.imwrite("test_first_frame.jpg", frame)
    print("  Saved: test_first_frame.jpg")

    h, w = frame.shape[:2]
    print(f"  Frame size: {w}x{h}")

    print("\nRunning easyocr on full frame...")
    reader = easyocr.Reader(["en"], gpu=False, verbose=False)
    results = reader.readtext(frame)

    # Draw all detections on a copy
    annotated = frame.copy()
    for bbox, text, conf in results:
        pts = np.array(bbox, dtype=np.int32)
        cv2.polylines(annotated, [pts], isClosed=True, color=(0, 255, 0), thickness=2)
        x, y = pts[0]
        cv2.putText(
            annotated, f"{text} ({conf:.2f})",
            (x, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1,
        )
        print(f"  [{conf:.2f}] '{text}'  @ {pts[0].tolist()}")

    cv2.imwrite("test_ocr_annotated.jpg", annotated)
    print("\nSaved: test_ocr_annotated.jpg")

    # Now specifically look for the clock
    print("\nLooking for clock pattern (M:SS or MM:SS)...")
    clock_found = None
    for bbox, text, conf in results:
        # colon or period separator: "2:54" or "2.54"
        m = re.search(r"(\d{1,2})[.:·](\d{2})", text)
        if m:
            mins, secs = int(m.group(1)), int(m.group(2))
            if secs < 60:
                clock_sec = mins * 60 + secs
                pts = np.array(bbox, dtype=np.int32)
                print(f"  CLOCK: '{text}' → {clock_sec}s remaining  conf={conf:.2f}  pos={pts[0].tolist()}")
                if clock_found is None:
                    clock_found = clock_sec

    if clock_found is not None:
        offset = clock_found - shot_time if shot_time else None
        print(f"\n  clock_at_start={clock_found}s  shot_time={shot_time}s  → shot at +{offset}s into clip")
    else:
        print("  No clock found in full frame.")
        print("\n  Trying bottom-right crop (bottom 20%, right 50%)...")
        crop = frame[int(h * 0.80):h, int(w * 0.50):w]
        crop_up = cv2.resize(crop, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        cv2.imwrite("test_clock_crop.jpg", crop_up)
        print("  Saved: test_clock_crop.jpg")
        crop_results = reader.readtext(crop_up, detail=1, allowlist="0123456789:")
        for bbox, text, conf in crop_results:
            print(f"  crop result: '{text}' conf={conf:.2f}")
            m = re.search(r"(\d{1,2}):(\d{2})", text)
            if m:
                mins, secs = int(m.group(1)), int(m.group(2))
                clock_sec = mins * 60 + secs
                print(f"  CLOCK FOUND IN CROP: {clock_sec}s remaining")


if __name__ == "__main__":
    main()
