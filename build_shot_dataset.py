#!/usr/bin/env python3.12
"""
Build a comprehensive NBA computer vision tagging dataset.

Fetches clips across multiple action types to support labeling of:
screens, passes, cuts, shooters, defenders, ball-handlers, etc.

Dataset structure:
    dataset/
        shot_made/
        shot_missed/
        turnover/
        foul/
        rebound/

Usage:
    python3.12 build_shot_dataset.py --n-games 50 --fps 24 --workers 200 --api-concurrency 3
"""
import argparse
import os
import random
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import cv2
import requests
from curl_cffi import requests as cf_requests
from nba_api.stats.endpoints import LeagueGameFinder, PlayByPlayV3
import nba_api.stats.library.http as _nba_http

# Patch nba_api to use curl_cffi to bypass TLS fingerprint detection
class _CfSession:
    def __init__(self):
        self._s = cf_requests.Session()

    def get(self, url, params=None, **kwargs):
        kwargs.pop("verify", None)
        kwargs.setdefault("headers", {}).update({
            "Referer": "https://stats.nba.com/",
            "x-nba-stats-origin": "stats",
            "x-nba-stats-token": "true",
        })
        return self._s.get(url, params=params, impersonate="chrome110", **kwargs)

_nba_http.NBAStatsHTTP.get_session = lambda self: _CfSession()

# Shared curl_cffi session for direct API calls (video URLs)
_cf = cf_requests.Session()

_api_sem: threading.Semaphore | None = None

# Token bucket rate limiter for stats.nba.com
class _RateLimiter:
    def __init__(self, rate):
        self.rate = rate          # requests per second
        self.tokens = rate
        self.last = time.monotonic()
        self.lock = threading.Lock()

    def acquire(self):
        with self.lock:
            now = time.monotonic()
            self.tokens += (now - self.last) * self.rate
            self.tokens = min(self.tokens, self.rate)
            self.last = now
            if self.tokens < 1:
                time.sleep((1 - self.tokens) / self.rate)
                self.tokens = 0
            else:
                self.tokens -= 1

_rate_limiter: _RateLimiter | None = None
QUALITY_FIELD = {"small": "surl", "medium": "murl", "large": "lurl"}

_NBA_HEADERS = {
    "Host": "stats.nba.com",
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/111.0.0.0 Safari/537.36",
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
    "Accept-Encoding": "gzip, deflate, br",
    "Connection": "keep-alive",
    "Referer": "https://stats.nba.com/",
    "x-nba-stats-origin": "stats",
    "x-nba-stats-token": "true",
    "Sec-Fetch-Dest": "empty",
    "Sec-Fetch-Mode": "cors",
    "Sec-Fetch-Site": "same-origin",
}

# Action types to collect and which folder they go into.
# Skips substitutions, timeouts, jump balls — not useful for tagging.
ACTION_CATEGORIES = {
    "Made Shot":   "shot_made",
    "Missed Shot": "shot_missed",
    "Turnover":    "turnover",
    "Foul":        "foul",
    "Rebound":     "rebound",
}

# Within each category, cap how many clips per game so one game
# doesn't dominate the dataset.
PER_GAME_CAP = {
    "shot_made":   30,
    "shot_missed": 30,
    "turnover":    15,
    "foul":        15,
    "rebound":     20,
}

# ── API ───────────────────────────────────────────────────────────────────────

def fetch_all_game_ids(season, season_type):
    _rate_limiter.acquire()
    with _api_sem:
        finder = LeagueGameFinder(
            player_or_team_abbreviation="T",
            season_nullable=season,
            season_type_nullable=season_type,
            league_id_nullable="00",
        )
    df = finder.get_data_frames()[0]
    return list(dict.fromkeys(df["GAME_ID"].tolist()))


def fetch_events(game_id):
    """Return list of (category, action_dict) for all taggable events with video."""
    _rate_limiter.acquire()
    with _api_sem:
        pbp = PlayByPlayV3(game_id=game_id, start_period=1, end_period=10)
    df = pbp.get_data_frames()[0]
    df = df[df["videoAvailable"] == 1]

    result = []
    counts = {cat: 0 for cat in PER_GAME_CAP}

    for row in df.itertuples():
        action_type = row.actionType
        if action_type not in ACTION_CATEGORIES:
            continue
        cat = ACTION_CATEGORIES[action_type]
        cap = PER_GAME_CAP[cat]
        if counts[cat] >= cap:
            continue
        result.append((cat, row._asdict()))
        counts[cat] += 1

    return result


def fetch_clip_url(game_id, event_id, quality):
    url = f"https://stats.nba.com/stats/videoeventsasset?GameID={game_id}&GameEventID={event_id}"
    _rate_limiter.acquire()
    with _api_sem:
        r = _cf.get(url, headers=_NBA_HEADERS, impersonate="chrome110", timeout=12)
    if r.status_code != 200:
        return None
    urls = r.json().get("resultSets", {}).get("Meta", {}).get("videoUrls", [])
    if not urls:
        return None
    field = QUALITY_FIELD[quality]
    return urls[0].get(field) or urls[0].get("lurl")


def download_clip(url):
    r = _cf.get(url, impersonate="chrome110", headers={"Referer": "https://www.nba.com/"}, timeout=60)
    r.raise_for_status()
    tmp = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
    tmp.write(r.content)
    tmp.close()
    return tmp.name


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

# ── worker ────────────────────────────────────────────────────────────────────

def process_event(idx, total, game_id, category, event, out_dirs, quality, fps):
    event_id = event["actionNumber"]
    player = event.get("playerNameI", "?")
    desc = str(event.get("description", ""))[:50]
    stem = f"{game_id}_{event_id}"

    clip_url = fetch_clip_url(game_id, event_id, quality)
    if not clip_url:
        print(f"  [{idx}/{total}] {category} {player} — no video, skipping")
        return 0

    clip_path = download_clip(clip_url)
    n = extract_frames(clip_path, out_dirs[category], stem, fps)
    os.unlink(clip_path)
    print(f"  [{idx}/{total}] {category:12s} {player} — {desc!r} → {n} frames")
    return n

# ── main ──────────────────────────────────────────────────────────────────────

def run(args):
    global _api_sem, _rate_limiter
    _api_sem = threading.Semaphore(args.api_concurrency)
    _rate_limiter = _RateLimiter(args.api_rate)

    out_dirs = {}
    for cat in ACTION_CATEGORIES.values():
        path = os.path.join(args.out, cat)
        os.makedirs(path, exist_ok=True)
        out_dirs[cat] = path

    print(f"Fetching game list for {args.season} {args.season_type}...")
    all_games = fetch_all_game_ids(args.season, args.season_type)
    print(f"  {len(all_games)} games available")
    random.shuffle(all_games)
    sampled_games = all_games[: args.n_games]
    print(f"  Randomly selected {len(sampled_games)} games\n")

    # Collect events across all games in parallel
    all_events = []  # list of (game_id, category, event)
    with ThreadPoolExecutor(max_workers=min(args.workers, len(sampled_games))) as ex:
        futures = {ex.submit(fetch_events, gid): gid for gid in sampled_games}
        for i, fut in enumerate(as_completed(futures), 1):
            gid = futures[fut]
            try:
                events = fut.result()
                all_events.extend((gid, cat, ev) for cat, ev in events)
                counts = {}
                for _, cat, _ in [(gid, c, e) for c, e in events]:
                    counts[cat] = counts.get(cat, 0) + 1
                summary = " | ".join(f"{c}:{n}" for c, n in counts.items())
                print(f"  [{i}/{len(sampled_games)}] Game {gid}: {len(events)} events  ({summary})")
            except Exception as e:
                print(f"  [{i}/{len(sampled_games)}] Game {gid}: failed — {e}")

    # Print category breakdown
    cat_counts = {}
    for _, cat, _ in all_events:
        cat_counts[cat] = cat_counts.get(cat, 0) + 1
    print(f"\n{len(all_events)} total events:")
    for cat, n in sorted(cat_counts.items()):
        print(f"  {cat:15s} {n}")

    if args.max_events:
        all_events = random.sample(all_events, min(args.max_events, len(all_events)))
        print(f"\nDownsampled to {len(all_events)} events")

    total = len(all_events)
    print(f"\nDownloading {total} clips...\n")

    total_frames = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futures = {
            ex.submit(process_event, i + 1, total, gid, cat, ev, out_dirs, args.quality, args.fps): i
            for i, (gid, cat, ev) in enumerate(all_events)
        }
        for fut in as_completed(futures):
            try:
                total_frames += fut.result()
            except Exception as e:
                print(f"  worker error: {e}")

    print(f"\nDone. {total_frames} frames saved to {args.out}/")
    for cat, path in out_dirs.items():
        print(f"  {cat:15s} {len(os.listdir(path))} files")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--season", default="2024-25")
    ap.add_argument("--season-type", default="Regular Season",
                    choices=["Regular Season", "Playoffs", "Pre Season"])
    ap.add_argument("--n-games", type=int, default=20)
    ap.add_argument("--max-events", type=int, default=None,
                    help="Cap total events across all games (randomly sampled)")
    ap.add_argument("--fps", type=float, default=10.0)
    ap.add_argument("--quality", choices=["small", "medium", "large"], default="large")
    ap.add_argument("--out", default="dataset")
    ap.add_argument("--workers", type=int, default=100)
    ap.add_argument("--api-concurrency", type=int, default=3)
    ap.add_argument("--api-rate", type=float, default=2.0,
                    help="Max stats.nba.com requests per second (default: 2)")
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()

    if args.seed is not None:
        random.seed(args.seed)

    run(args)
