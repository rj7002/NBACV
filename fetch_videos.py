"""
Fetch NBA shot clip URLs and print them. No downloading, no frames.

Usage:
    python3 fetch_videos.py                        # 5 random games, all shots
    python3 fetch_videos.py --n-games 10 --result made
    python3 fetch_videos.py --season 2023-24 --max-shots 50
"""
import argparse
import os
import random

from curl_cffi import requests as cf

STATS_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125 Safari/537.36"
    ),
    "Referer": "https://www.nba.com/",
    "Accept": "application/json",
    "x-nba-stats-origin": "stats",
    "x-nba-stats-token": "true",
}

def session():
    s = cf.Session()
    s.headers.update(STATS_HEADERS)
    return s

def fetch_game_ids(s, season, season_type):
    url = (
        f"https://stats.nba.com/stats/leaguegamefinder"
        f"?PlayerOrTeam=T&Season={season}&SeasonType={season_type}&LeagueID=00"
    )
    r = s.get(url, impersonate="chrome")
    r.raise_for_status()
    rs = r.json()["resultSets"][0]
    gid_i = rs["headers"].index("GAME_ID")
    return list(dict.fromkeys(row[gid_i] for row in rs["rowSet"]))

def fetch_shots(s, game_id, result_filter):
    url = (
        f"https://stats.nba.com/stats/playbyplayv3"
        f"?GameID={game_id}&StartPeriod=1&EndPeriod=10"
    )
    r = s.get(url, impersonate="chrome")
    r.raise_for_status()
    actions = r.json()["game"]["actions"]
    shots = [a for a in actions if a["isFieldGoal"] == 1 and a.get("videoAvailable") == 1]
    if result_filter == "made":
        shots = [a for a in shots if a["shotResult"] == "Made"]
    elif result_filter == "missed":
        shots = [a for a in shots if a["shotResult"] == "Missed"]
    return shots

def fetch_clip_url(s, game_id, event_id):
    url = (
        f"https://stats.nba.com/stats/videoeventsasset"
        f"?GameID={game_id}&GameEventID={event_id}"
    )
    r = s.get(url, impersonate="chrome")
    r.raise_for_status()
    urls = r.json()["resultSets"]["Meta"]["videoUrls"]
    if not urls:
        return None
    return urls[0].get("lurl") or urls[0].get("murl") or urls[0].get("surl")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--season", default="2024-25")
    ap.add_argument("--season-type", default="Regular Season")
    ap.add_argument("--n-games", type=int, default=5)
    ap.add_argument("--result", choices=["made", "missed", "both"], default="both")
    ap.add_argument("--max-shots", type=int, default=None)
    ap.add_argument("--out-dir", default="video_urls")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    s = session()

    print(f"Fetching game IDs for {args.season} {args.season_type}...")
    all_ids = fetch_game_ids(s, args.season, args.season_type)
    game_ids = random.sample(all_ids, min(args.n_games, len(all_ids)))
    print(f"Sampled {len(game_ids)} games\n")

    result_filter = None if args.result == "both" else args.result
    all_clips = []

    for game_id in game_ids:
        print(f"  Game {game_id}...", end=" ", flush=True)
        shots = fetch_shots(s, game_id, result_filter)
        print(f"{len(shots)} shots")
        for shot in shots:
            event_id = shot["actionNumber"]
            try:
                url = fetch_clip_url(s, game_id, event_id)
            except Exception:
                continue
            if url:
                result = shot["shotResult"].lower()
                all_clips.append((game_id, event_id, result, url))
                print(f"    [{result:6s}] event {event_id}: {url}")

    if args.max_shots and len(all_clips) > args.max_shots:
        all_clips = random.sample(all_clips, args.max_shots)

    made_path = os.path.join(args.out_dir, "made.txt")
    missed_path = os.path.join(args.out_dir, "missed.txt")

    with open(made_path, "w") as fm, open(missed_path, "w") as fms:
        for game_id, event_id, result, url in all_clips:
            line = f"{game_id},{event_id},{url}\n"
            (fm if result == "made" else fms).write(line)

    print(f"\nTotal clips: {len(all_clips)}")
    print(f"Saved to {args.out_dir}/made.txt and missed.txt")

if __name__ == "__main__":
    main()
