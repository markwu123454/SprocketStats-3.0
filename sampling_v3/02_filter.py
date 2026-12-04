#!/usr/bin/env python3
"""
Step 2 — Filter pool to matches with at least one FIRST-channel YouTube video.

Reads  state/pool.jsonl
Writes state/pool_filtered.jsonl

Calls the YouTube Data API to check each unique video's channel title.
Caches results so each video ID is only queried once.
"""

import json
import os
import pathlib
import re
import sys
from typing import Optional

import dotenv
import yaml
from googleapiclient.discovery import build
from tqdm import tqdm

dotenv.load_dotenv()

HERE = pathlib.Path(__file__).parent
ROOT = HERE.parent

CFG       = yaml.safe_load((HERE / "config.yaml").read_text(encoding="utf-8"))
STATE_DIR = HERE / CFG.get("state_dir", "state")
POOL_IN   = STATE_DIR / "pool.jsonl"
POOL_OUT  = STATE_DIR / "pool_filtered.jsonl"

VID_RE = re.compile(r"(?:v=|youtu\.be/)([^&\n?#]+)")


def extract_video_id(url: str) -> Optional[str]:
    m = VID_RE.search(url)
    return m.group(1) if m else None


def is_first_channel(video_id: str, youtube, cache: dict) -> bool:
    if video_id in cache:
        return cache[video_id]
    try:
        resp   = youtube.videos().list(part="snippet", id=video_id).execute()
        result = bool(
            resp.get("items")
            and "FIRST" in resp["items"][0]["snippet"]["channelTitle"]
        )
    except Exception:
        result = False
    cache[video_id] = result
    return result


def main():
    if not POOL_IN.exists():
        sys.exit(f"[error] {POOL_IN} not found — run 01_sample.py first")

    yt_key = os.environ.get("YT_API_KEY", "")
    if not yt_key:
        sys.exit("[error] YT_API_KEY not set in environment")

    youtube  = build("youtube", "v3", developerKey=yt_key)
    pool     = [json.loads(l) for l in POOL_IN.read_text(encoding="utf-8").splitlines() if l.strip()]
    print(f"Loaded {len(pool)} entries from pool")

    cache: dict     = {}
    filtered        = []
    no_video        = 0
    no_first        = 0

    for match in tqdm(pool, desc="checking channels"):
        videos = match.get("videos", [])
        if not videos:
            no_video += 1
            continue

        first_videos = []
        for url in videos:
            vid_id = extract_video_id(url)
            if vid_id and is_first_channel(vid_id, youtube, cache):
                first_videos.append(url)

        if first_videos:
            filtered.append({**match, "videos": first_videos})
        else:
            no_first += 1

    POOL_OUT.write_text(
        "\n".join(json.dumps(m) for m in filtered) + "\n",
        encoding="utf-8",
    )
    print(f"\nFiltered pool → {POOL_OUT}")
    print(f"  Passed (≥1 FIRST video) : {len(filtered)}")
    print(f"  No YouTube video at all : {no_video}")
    print(f"  Has video, not FIRST    : {no_first}")
    print(f"\nNext: run 03_run.py")


if __name__ == "__main__":
    main()
