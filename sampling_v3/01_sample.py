#!/usr/bin/env python3
"""
Step 1 — Build the TBA match pool.

Stratified sampling: strata = year × week_label.
Cluster-samples n_events_per_stratum events per stratum, then picks exactly
1 match per event (prioritising matches that already have YouTube videos).

Pool is shuffled with the configured seed so years and strata are interleaved —
stopping 03_run.py early still gives good temporal and geographic coverage.

Outputs state/pool.jsonl — one line per candidate match.
Safe to re-run: overwrites pool.jsonl only; does not touch manifest.jsonl.
"""

import json
import os
import pathlib
import random
import sys
import time
from collections import defaultdict
from typing import Optional

import dotenv
import requests
import yaml
from tqdm import tqdm

HERE = pathlib.Path(__file__).parent
ROOT = HERE.parent
dotenv.load_dotenv(ROOT / "hrnet" / ".env")

CFG       = yaml.safe_load((HERE / "config.yaml").read_text(encoding="utf-8"))
STATE_DIR = HERE / CFG.get("state_dir", "state")
STATE_DIR.mkdir(exist_ok=True)
POOL_PATH = STATE_DIR / "pool.jsonl"

TBA_BASE      = "https://www.thebluealliance.com/api/v3"
API_KEY       = os.environ.get("TBA_API_KEY") or os.environ.get("TBA_KEY", "")
REQUEST_DELAY = 0.2

COMP_WEEKS  = list(range(7))   # TBA week values 0–6  →  human labels 1–7
CHAMP_TYPES = {3, 4}           # Champ Division / Einstein

SESSION = requests.Session()
SESSION.headers["X-TBA-Auth-Key"] = API_KEY


# ── TBA helpers ───────────────────────────────────────────────────────────────

def tba_get(path: str, pbar: Optional[tqdm] = None, retries: int = 3):
    url = f"{TBA_BASE}{path}"
    for attempt in range(retries):
        try:
            r = SESSION.get(url, timeout=15)
        except requests.RequestException as exc:
            tqdm.write(f"  [warn] {exc}, retry {attempt + 1}/{retries}")
            time.sleep(2 ** attempt)
            continue
        if r.status_code == 200:
            if pbar:
                pbar.update(1)
            time.sleep(REQUEST_DELAY)
            return r.json()
        if r.status_code in {304, 404}:
            if pbar:
                pbar.update(1)
            return None
        if r.status_code == 429:
            wait = int(r.headers.get("Retry-After", 5))
            tqdm.write(f"  [warn] rate-limited, sleeping {wait}s")
            time.sleep(wait)
    return None


def get_week_label(event: dict) -> Optional[str]:
    etype = event.get("event_type")
    week  = event.get("week")
    if etype in CHAMP_TYPES:
        return "cmp"
    if etype == 2:
        return "dcmp"
    if etype in {5, 6} or week is None:
        return None
    if week in COMP_WEEKS:
        return str(week + 1)
    return None


def yt_urls(match: dict) -> list:
    return [
        f"https://www.youtube.com/watch?v={v['key']}"
        for v in match.get("videos", [])
        if v.get("type") == "youtube"
    ]


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    years    = CFG["years"]
    n_events = CFG["n_events_per_stratum"]
    seed     = CFG["seed"]
    rng      = random.Random(seed)

    if not API_KEY:
        sys.exit("[error] TBA_API_KEY / TBA_KEY not set in environment")

    print(f"TBA sampler  years={years}  n_events/stratum={n_events}  seed={seed}")

    # 1. Fetch all events and bin into (year × week_label) strata
    strata: dict = defaultdict(list)
    print("\nFetching event lists...")
    for year in years:
        events = tba_get(f"/events/{year}") or []
        for ev in events:
            label = get_week_label(ev)
            if label is None:
                continue
            skey = f"{year}_w{label}" if label.isdigit() else f"{year}_{label}"
            strata[skey].append(ev)
        print(f"  {year}: {len([e for e in events if get_week_label(e)])} usable events")

    total_events = sum(len(v) for v in strata.values())
    print(f"\nTotal: {total_events} events across {len(strata)} strata")

    # 2. Cluster-sample events, queue up match fetches
    event_queue = []
    for skey, events in strata.items():
        chosen = rng.sample(events, min(n_events, len(events)))
        year_str, raw_label = skey.split("_", 1)
        year = int(year_str)
        wl   = raw_label.lstrip("w")   # "w3"→"3", "dcmp"→"dcmp", "cmp"→"cmp"
        for ev in chosen:
            event_queue.append((ev, year, wl))

    # 3. Fetch 1 match per event
    pool = []
    print(f"\nFetching matches for {len(event_queue)} events...")
    with tqdm(total=len(event_queue), desc="events", unit="ev") as pbar:
        for ev, year, wl in event_queue:
            pbar.set_postfix_str(ev["key"], refresh=True)
            matches = tba_get(f"/event/{ev['key']}/matches", pbar=pbar) or []
            matches = [m for m in matches if m.get("comp_level") in {"qm", "sf", "f"}]
            if not matches:
                continue

            # Prefer matches that already have YouTube videos
            with_yt = [m for m in matches if yt_urls(m)]
            chosen  = rng.choice(with_yt if with_yt else matches)

            pool.append({
                "match_key":  chosen["key"],
                "event_key":  ev["key"],
                "year":       year,
                "week_label": wl,
                "event_type": ev.get("event_type"),
                "comp_level": chosen.get("comp_level"),
                "country":    ev.get("country", ""),
                "state_prov": ev.get("state_prov", ""),
                "videos":     yt_urls(chosen),
            })

    # 4. Shuffle so 03_run.py gets interleaved year/stratum coverage
    rng.shuffle(pool)

    POOL_PATH.write_text(
        "\n".join(json.dumps(m) for m in pool) + "\n",
        encoding="utf-8",
    )

    with_vid = sum(1 for m in pool if m["videos"])
    print(f"\nPool written → {POOL_PATH}")
    print(f"  Total matches : {len(pool)}")
    print(f"  With YT video : {with_vid}")
    print(f"  No video      : {len(pool) - with_vid}")
    print(f"\nNext: run 02_filter.py")


if __name__ == "__main__":
    main()
