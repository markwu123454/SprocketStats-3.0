#!/usr/bin/env python3
"""
Step 3 — Download → split views → extract frames → upload to R2 → manifest.

Self-driving: runs until target_frames is reached, always finishing the
current match before stopping. Interrupt-safe: re-run at any time and it
picks up from where it left off.

To extend the dataset: raise target_frames in config.yaml and re-run.
To expand the pool:    raise n_events_per_stratum and re-run 01_sample.py,
                       then 02_filter.py, then re-run this script.

Prereqs: yt-dlp and ffmpeg on PATH.

Note: if killed mid-match, that match will be re-processed on resume and may
produce duplicate manifest lines. Deduplicate at training time on
(match_key, view, frame_idx).

Usage:
    python 03_run.py
    python 03_run.py --dry-run    # show plan without downloading
"""

import argparse
import importlib.util
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import date
from fractions import Fraction
from typing import Optional

import boto3
import dotenv
import yaml
from botocore.config import Config as BotoConfig
from tqdm import tqdm


class CookieExpiredError(Exception):
    """Raised when yt-dlp reports a 401 -- the YouTube cookie file has gone
    stale. Every subsequent match will fail the same way, so this aborts the
    whole run rather than burning time working through the rest of the pool."""

# ── Paths ─────────────────────────────────────────────────────────────────────
HERE           = pathlib.Path(__file__).parent
ROOT           = HERE.parent
COOKIES        = ROOT / "www.youtube.com_cookies.txt"
BROADCAST_PIPE = ROOT / "broadcast" / "pipeline"
BROADCAST_DATA = ROOT / "broadcast" / "data"

dotenv.load_dotenv(ROOT / "hrnet" / ".env")


# ── Config ────────────────────────────────────────────────────────────────────
def load_cfg() -> dict:
    return yaml.safe_load((HERE / "config.yaml").read_text(encoding="utf-8"))


# ── Split-views loader (numeric filename → importlib) ─────────────────────────
def _load_split_views():
    p    = ROOT / "homography" / "pipeline" / "00_split_views.py"
    spec = importlib.util.spec_from_file_location("split_views", p)
    mod  = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


sv = _load_split_views()


# ── State helpers ─────────────────────────────────────────────────────────────
def count_frames(manifest_path: pathlib.Path) -> int:
    if not manifest_path.exists():
        return 0
    return sum(1 for l in manifest_path.read_text(encoding="utf-8").splitlines() if l.strip())


def load_completed(state_dir: pathlib.Path) -> set:
    p = state_dir / "completed.txt"
    if not p.exists():
        return set()
    return set(p.read_text(encoding="utf-8").splitlines())


def mark_completed(state_dir: pathlib.Path, match_key: str) -> None:
    with open(state_dir / "completed.txt", "a", encoding="utf-8") as f:
        f.write(match_key + "\n")


def append_records(manifest_path: pathlib.Path, records: list) -> None:
    if not records:
        return
    block = "".join(json.dumps(r) + "\n" for r in records)
    with open(manifest_path, "a", encoding="utf-8") as f:
        f.write(block)


# ── R2 ───────────────────────────────────────────────────────────────────────
def make_r2():
    return boto3.client(
        "s3",
        endpoint_url=os.environ["R2_ENDPOINT_URL"],
        aws_access_key_id=os.environ["R2_ACCESS_KEY_ID"],
        aws_secret_access_key=os.environ["R2_SECRET_ACCESS_KEY"],
        config=BotoConfig(
            signature_version="s3v4",
            retries={"max_attempts": 5, "mode": "standard"},
        ),
    )


def upload_file(s3, local: pathlib.Path, bucket: str, key: str,
                retries: int = 3) -> bool:
    for attempt in range(retries):
        try:
            s3.upload_file(
                str(local), bucket, key,
                ExtraArgs={"ContentType": "image/jpeg"},
            )
            return True
        except Exception as exc:
            if attempt == retries - 1:
                tqdm.write(f"    [upload error] {key}: {exc}")
                return False
            time.sleep(2 ** attempt)
    return False


# ── Video helpers ─────────────────────────────────────────────────────────────
def cookie_args() -> list:
    return ["--cookies", str(COOKIES)] if COOKIES.exists() else []


# Both are yt-dlp's observed signatures for a stale/insufficient YouTube
# cookie: a literal 401, or its anti-bot interstitial (returned without any
# "401" in the text at all -- confirmed on a training_round_3 run where 198/209
# matches failed this way and the 401-only check never caught it).
COOKIE_DEAD_RE = re.compile(r"HTTP Error 401|Sign in to confirm you.{0,3}re not a bot", re.I)


def download_video(url: str, out_path: str) -> bool:
    cmd = [
        "yt-dlp",
        "--no-warnings",
        "--remote-components", "ejs:github",
        *cookie_args(),
        "-f", "bestvideo[ext=mp4]+bestaudio[ext=m4a]/bestvideo[ext=mp4]/bestvideo+bestaudio/best",
        "--merge-output-format", "mp4",
        "-o", out_path,
        url,
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, timeout=600)
        if result.returncode != 0:
            stderr = result.stderr.decode(errors="replace")
            tqdm.write(f"    [yt-dlp error] {stderr[:300]}")
            if COOKIE_DEAD_RE.search(stderr):
                raise CookieExpiredError(
                    f"yt-dlp rejected {url} (stale cookie) -- "
                    f"the YouTube cookie file ({COOKIES}) needs to be re-exported."
                )
        return result.returncode == 0
    except subprocess.TimeoutExpired:
        tqdm.write("    [error] yt-dlp timed out")
        return False
    except CookieExpiredError:
        raise
    except Exception as exc:
        tqdm.write(f"    [error] yt-dlp: {exc}")
        return False


def get_duration(video_path: str) -> Optional[float]:
    try:
        r = subprocess.run(
            ["ffprobe", "-v", "error",
             "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1",
             video_path],
            capture_output=True, text=True, check=True,
        )
        return float(r.stdout.strip())
    except Exception as exc:
        tqdm.write(f"    [error] ffprobe: {exc}")
        return None


def get_dimensions(video_path: str) -> Optional[tuple]:
    """(width, height) of the source video -- needed to express the unsplit
    'main' extraction's box as [0,0,W,H] in the manifest (it has no crop box
    of its own since nothing is cropped)."""
    try:
        r = subprocess.run(
            ["ffprobe", "-v", "error",
             "-select_streams", "v:0",
             "-show_entries", "stream=width,height",
             "-of", "csv=s=x:p=0",
             video_path],
            capture_output=True, text=True, check=True,
        )
        w, h = r.stdout.strip().split("x")
        return int(w), int(h)
    except Exception as exc:
        tqdm.write(f"    [error] ffprobe dimensions: {exc}")
        return None


# ── Broadcast match-window (optional, best-effort) ─────────────────────────────
def _run_broadcast_step(script: str, args: list) -> bool:
    cmd = [sys.executable, str(BROADCAST_PIPE / script), *args]
    result = subprocess.run(cmd, capture_output=True, timeout=600)
    if result.returncode != 0:
        tqdm.write(f"    [broadcast] {script} failed: {result.stderr.decode()[:300]}")
        return False
    return True


def broadcast_match_window(video_path: str, match_key: str, year: int) -> Optional[tuple]:
    """
    Run broadcast/'s clock-detection pipeline on this match's video to get
    its active-play window (start_sec, end_sec) -- excludes pregame/
    postgame CG slates that would otherwise waste detect_view_segments'
    sections and, worse, sometimes produce a false split when a section
    straddles a slate boundary (see homography/pipeline/00_split_views.py).

    Best-effort: any failure (broadcast/ missing, a pipeline step failing,
    the clock not being confidently read) returns None and the caller
    falls back to detect_view_segments' own whole-video margin -- this must
    never be what blocks a match from being sampled.

    broadcast/'s 03_extract.py and 04_identify.py locate the video by a
    fixed <repo_root>/<match>.mp4 convention rather than an explicit path
    argument, so this copies the downloaded video there under match_key
    for the run and removes every artifact it creates (the copied video,
    the per-match audio cache, and the 4 generated broadcast/data/
    <match_key>_*.json files) before returning, regardless of outcome.
    """
    if not BROADCAST_PIPE.exists():
        return None

    video_copy = ROOT / f"{match_key}.mp4"
    cleanup = [
        video_copy,
        BROADCAST_DATA / "audio" / f"{match_key}.wav",
        BROADCAST_DATA / f"{match_key}_phases.json",
        BROADCAST_DATA / f"{match_key}_regions.json",
        BROADCAST_DATA / f"{match_key}_regions_timeline.json",
        BROADCAST_DATA / f"{match_key}_match.json",
    ]
    try:
        shutil.copy2(video_path, video_copy)
        # 01_audio.py only cross-checks/refines the window against an audio
        # cue profile, which currently only exists for 2026 (see
        # broadcast/data/cue_profiles/) -- 04_identify.py already treats a
        # missing phases.json as optional and falls back to clock-only
        # detection, so a failure here (e.g. no profile for this year) must
        # not block the rest of the chain.
        _run_broadcast_step("01_audio.py", ["--video", str(video_copy), "--year", str(year), "--save"])
        steps_ok = (
            _run_broadcast_step("02_detect_overlay.py", ["--video", str(video_copy), "--save"])
            and _run_broadcast_step("03_extract.py", ["--match", match_key, "--save"])
            and _run_broadcast_step("04_identify.py", ["--match", match_key, "--save"])
        )
        if not steps_ok:
            return None

        match_json = BROADCAST_DATA / f"{match_key}_match.json"
        if not match_json.exists():
            return None
        window = json.loads(match_json.read_text(encoding="utf-8")).get("window") or {}
        start_sec, end_sec = window.get("start_sec"), window.get("end_sec")
        if start_sec is None or end_sec is None:
            return None
        return float(start_sec), float(end_sec)
    except Exception as exc:
        tqdm.write(f"    [broadcast] window detection failed: {exc}")
        return None
    finally:
        for p in cleanup:
            p.unlink(missing_ok=True)


# ── Frame extraction ─────────────────────────────────────────────────────────
def _extract_and_upload_view(
    s3, video_path: str, tmp: pathlib.Path, match: dict, cfg: dict,
    batch_id: str, duration: float, video_w: int, video_h: int,
    view_name: str, box: Optional[list],
    t0_sec: float, t1_sec: float, split: bool, pbar: tqdm,
    manifest_records: list,
) -> bool:
    """
    Extract frames for one view over [t0_sec, t1_sec) and upload to R2,
    appending a manifest record per uploaded frame (mutates manifest_records
    in place).

    `box` is None for the unsplit whole-frame extraction (split=False);
    otherwise a [x0,y0,x1,y1] crop. The manifest records the actual box used
    -- [0,0,video_w,video_h] when box is None -- rather than view_name: a
    view_name like "view0" is an opaque per-detection-call reading-order
    index (see label_views in 00_split_views.py), not a stable identifier,
    so there's no way to tell from it whether a crop actually happened or
    where it landed. frame_idx/seconds_from_start are computed against the
    FULL video's timeline rather than the segment's, so frames from
    different views/segments at the same instant share frame_idx and stay
    joinable downstream.

    Returns False only on an upload failure (fatal for the match) -- an
    ffmpeg extraction failure is logged and treated as 0 frames for this view.
    """
    match_key = match["match_key"]
    fps_str   = cfg["fps"]
    period    = 1.0 / float(Fraction(fps_str))
    quality   = cfg["jpeg_quality"]
    bucket    = cfg["r2_bucket"]
    prefix    = cfg["r2_prefix"]
    pub_base  = cfg["public_base_url"]

    if box is not None:
        x0, y0, x1, y1 = box
        w, h = x1 - x0, y1 - y0
        if w <= 0 or h <= 0:
            return True
        vf = f"crop={w}:{h}:{x0}:{y0},fps={fps_str}"
        manifest_box = box
    else:
        vf = f"fps={fps_str}"
        manifest_box = [0, 0, video_w, video_h]

    view_dir = tmp / f"{view_name}_{round(t0_sec * 1000)}"
    view_dir.mkdir()
    out_pat = str(view_dir / "frame_%06d.jpg")

    pbar.set_postfix_str(f"{match_key}/{view_name} extracting...", refresh=True)
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error"]
    if t0_sec > 0:
        cmd += ["-ss", f"{t0_sec:.3f}"]
    cmd += ["-i", video_path]
    if t1_sec < duration:
        cmd += ["-t", f"{t1_sec - t0_sec:.3f}"]
    cmd += ["-vf", vf, "-q:v", str(quality), "-f", "image2", out_pat]

    result = subprocess.run(cmd, capture_output=True)
    if result.returncode != 0:
        tqdm.write(
            f"  [warn] {match_key}/{view_name} ffmpeg: "
            f"{result.stderr.decode()[:200]}"
        )
        return True

    frame_files = sorted(view_dir.glob("frame_*.jpg"))
    pbar.set_postfix_str(
        f"{match_key}/{view_name} uploading {len(frame_files)} frames...",
        refresh=True,
    )

    for frame_file in frame_files:
        # ffmpeg outputs 1-indexed filenames (frame_000001.jpg, ...)
        n_1idx    = int(frame_file.stem.split("_")[1])
        t_start   = t0_sec + (n_1idx - 1) * period
        frame_idx = round(t_start / period)
        t_end     = max(0.0, duration - t_start)

        r2_key = f"{prefix}/{match_key}/{view_name}/frame_{frame_idx:06d}.jpg"

        if not upload_file(s3, frame_file, bucket, r2_key):
            return False

        manifest_records.append({
            "url":                f"{pub_base}/{r2_key}",
            "match_key":          match_key,
            "event_key":          match["event_key"],
            "year":               match["year"],
            "week_label":         match["week_label"],
            "event_type":         match["event_type"],
            "comp_level":         match["comp_level"],
            "country":            match["country"],
            "state_prov":         match["state_prov"],
            "box":                manifest_box,
            "split":              split,
            "frame_idx":          frame_idx,
            "seconds_from_start": round(t_start, 3),
            "seconds_until_end":  round(t_end, 3),
            "total_duration":     round(duration, 3),
            "batch_id":           batch_id,
        })

    return True


# ── Per-match pipeline ────────────────────────────────────────────────────────
def process_match(
    match: dict,
    s3,
    cfg: dict,
    manifest_path: pathlib.Path,
    state_dir: pathlib.Path,
    pbar: tqdm,
) -> int:
    """
    Full pipeline for one match.
    Returns the number of frames appended to the manifest (0 on failure).
    On failure the match is NOT marked completed and will be retried.

    Always extracts the unsplit whole-frame stream (view="main", split=False)
    so no match is ever lost to a bad or missed view split. If
    detect_view_segments finds a confident split anywhere in the video, the
    per-view crops for each detected layout segment (split=True) are
    extracted and uploaded in addition -- never instead.
    """
    match_key = match["match_key"]
    video_url = match["videos"][0]
    batch_id  = date.today().isoformat()

    short = video_url.split("v=")[-1][:11] if "v=" in video_url else video_url[-11:]
    pbar.set_postfix_str(f"{match_key} [{short}] downloading...", refresh=True)

    with tempfile.TemporaryDirectory() as _tmp:
        tmp        = pathlib.Path(_tmp)
        video_path = str(tmp / "video.mp4")

        # 1. Download
        dl_ok      = download_video(video_url, video_path)
        candidates = sorted(tmp.glob("video.*"), key=lambda p: p.stat().st_size, reverse=True)
        if not candidates or candidates[0].stat().st_size < 10_240:
            tqdm.write(f"  [skip] {match_key}: download produced no usable file")
            return 0
        best       = candidates[0]
        if not dl_ok:
            # Partial file left by a failed download — skip it so the next run
            # retries with fresh cookies rather than using incomplete data.
            tqdm.write(f"  [retry] {match_key}: download failed, will retry next run")
            return 0
        video_path = str(best)

        # 2. Duration + dimensions
        duration = get_duration(video_path)
        if duration is None:
            tqdm.write(f"  [skip] {match_key}: could not read duration")
            return 0
        dims = get_dimensions(video_path)
        if dims is None:
            tqdm.write(f"  [skip] {match_key}: could not read dimensions")
            return 0
        video_w, video_h = dims

        # 3. Match window (best-effort) + view split (may vary over time --
        #    see detect_view_segments)
        pbar.set_postfix_str(f"{match_key} finding match window...", refresh=True)
        window = broadcast_match_window(video_path, match_key, match["year"])

        pbar.set_postfix_str(f"{match_key} detecting views...", refresh=True)
        if window:
            result = sv.detect_view_segments(video_path, start_sec=window[0], end_sec=window[1])
        else:
            result = sv.detect_view_segments(video_path)
        segments = result["segments"] if result["split"] else []
        win_str  = f"window={window[0]:.1f}-{window[1]:.1f}s" if window else "window=none"
        tqdm.write(
            f"  {match_key}: split={result['split']} segments={len(segments)}"
            f"  {win_str}  ({duration:.1f}s)"
        )

        # 4. Extract frames + upload. Whole-frame safety copy first, then
        #    each view of each detected layout segment.
        records: list = []
        ok = _extract_and_upload_view(
            s3, video_path, tmp, match, cfg, batch_id, duration, video_w, video_h,
            view_name="main", box=None, t0_sec=0.0, t1_sec=duration,
            split=False, pbar=pbar, manifest_records=records,
        )
        for seg in segments:
            if not ok:
                break
            t0_sec, t1_sec = seg["t0"] * duration, seg["t1"] * duration
            for view_name, box in seg["views"].items():
                ok = _extract_and_upload_view(
                    s3, video_path, tmp, match, cfg, batch_id, duration, video_w, video_h,
                    view_name=view_name, box=box, t0_sec=t0_sec, t1_sec=t1_sec,
                    split=True, pbar=pbar, manifest_records=records,
                )
                if not ok:
                    break

        if not ok:
            tqdm.write(f"  [error] {match_key}: upload failed — will retry next run")
            return 0

    if not records:
        tqdm.write(f"  [warn] {match_key}: no frames extracted — skipping permanently")
        mark_completed(state_dir, match_key)  # video is genuinely empty/unreadable
        return 0

    # Write all records then mark completed.
    # If killed between these two lines, next run will re-process this match
    # and append duplicate records. Deduplicate at training time on
    # (match_key, view, frame_idx).
    append_records(manifest_path, records)
    mark_completed(state_dir, match_key)
    return len(records)


# ── Main loop ─────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true",
                    help="show plan without downloading anything")
    args = ap.parse_args()

    cfg           = load_cfg()
    state_dir     = HERE / cfg.get("state_dir", "state")
    manifest_path = HERE / cfg.get("manifest_file", "manifest.jsonl")
    pool_path     = state_dir / "pool_filtered.jsonl"
    target        = cfg["target_frames"]

    if not pool_path.exists():
        sys.exit(
            f"[error] {pool_path} not found\n"
            f"        Run 01_sample.py then 02_filter.py first."
        )

    pool      = [json.loads(l) for l in pool_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    completed = load_completed(state_dir)
    pending   = [m for m in pool if m["match_key"] not in completed]
    current   = count_frames(manifest_path)

    print(f"Target  : {target:,} frames")
    print(f"Current : {current:,} frames  ({100 * current / target:.1f}%)")
    print(f"Pool    : {len(pool)} matches  |  {len(completed)} done  |  {len(pending)} pending")

    if current >= target:
        print(f"\nTarget already met. Raise target_frames in config.yaml to continue.")
        return

    if not pending:
        print(
            f"\nPool exhausted at {current:,} frames.\n"
            f"Raise n_events_per_stratum in config.yaml and re-run 01_sample.py."
        )
        return

    fps_float = float(Fraction(cfg["fps"]))
    period    = 1.0 / fps_float

    if args.dry_run:
        need       = target - current
        per_match  = int((180 / period) * 2)   # rough: 3-min video, 2 views avg
        need_match = max(1, need // per_match)
        print(f"\n[dry-run] need ~{need:,} more frames (~{need_match} more matches)")
        print(f"[dry-run] fps={cfg['fps']}  period={period:.1f}s  ~{per_match} frames/match")
        print(f"[dry-run] first 5 pending:")
        for m in pending[:5]:
            print(f"          {m['match_key']}  ({m['year']} w{m['week_label']}"
                  f"  {m['state_prov'] or m['country']})")
        return

    s3 = make_r2()

    cookie_expired = False
    with tqdm(
        total=len(pending), desc="matches", unit="match",
        dynamic_ncols=True, colour="cyan",
    ) as pbar:
        for match in pending:
            if current >= target:
                tqdm.write(f"\nTarget of {target:,} frames reached. Stopping.")
                break

            try:
                added = process_match(match, s3, cfg, manifest_path, state_dir, pbar)
            except CookieExpiredError as exc:
                tqdm.write(f"\n[fatal] {exc}")
                cookie_expired = True
                break
            current += added
            pbar.update(1)
            tqdm.write(
                f"  → {match['match_key']}: +{added} frames  "
                f"(total {current:,} / {target:,})"
            )

    if cookie_expired:
        sys.exit(
            f"\n[stopped] YouTube cookie expired after {current:,} / {target:,} frames.\n"
            f"          Re-export {COOKIES.name} and re-run -- already-completed "
            f"matches are skipped automatically."
        )

    print(f"\nDone.  {current:,} / {target:,} frames in {manifest_path.name}")
    if current < target:
        print(f"Still need {target - current:,} more frames. Re-run or expand the pool.")


if __name__ == "__main__":
    main()
