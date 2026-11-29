"""Every non-broadcast angle of one match through the steps that need no broadcast overlay, and a
shared clock with the broadcast, as input for multi-camera tracking.

Angles come from pipelines/data/multiview.json ({match: {angle: {youtube, source, video}}}); each
non-broadcast angle's video is pipelines/data/<match>_<angle>.mp4 and every output is keyed by that
stem. The broadcast angle goes through match_grid instead (it needs the overlay, and its outputs
are keyed by the bare match key).

  phases      broadcast detect_phases on the angle's own audio: the field's cues are audible from
              any seat, so this works without an overlay
  homography  broadcast split_views -> homography detect_tags (40 frames) -> solve_pose, without
              --refit so intrinsics already in data/calibration are kept (see below)
  tracks      mtmct track_robots with match_grid's YOLO26-L pose spotter + OCR naming, layout
              "<match>_<angle>" from broadcast/run/layouts.py; raw detections also saved to
              data/<match>_<angle>_yolo_raw.json
  sync        offset of each angle's clock from the broadcast's -> data/<match>_sync.json

Run from the repo root, after match_grid has run on the broadcast (sync needs its phases):
    .venv\\Scripts\\python -m pipelines.run.match_angles 2026cmptx_sf12m1
    .venv\\Scripts\\python -m pipelines.run.match_angles 2026cmptx_sf12m1 --redo sync

What was measured on the first four matches (2026cmptx sf2m1/sf12m1/sf13m1, 2026gal_qm87):
  - "orbit" (FRC 1690's 4K driver-station fisheye) reads 4-11 tags. Galileo's view sees 11 and
    fits its own intrinsics (held-out ~2 px); the Einstein views see 4-6 and their fits were
    refused (held-out 120-160 px), so their intrinsics files were seeded by hand with Galileo's fit
    (same camera; recorded under "seeded_from"). That is why this step never passes --refit.
  - "stands" (FRC 1676's 1080p arena camera) reads no tags at all (~15 px, blurred), so it has no
    pose; homography/run/calibrate_ui.py is the fallback for it.
  - The tracker's and OCR's pixel constants were tuned on 1080p broadcast views (robots ~100 px).
    Orbit robots run from ~80 px far to 500+ px near the camera, and on 2026cmptx_sf12m1 its
    tracks took 344 jump splits and named 59% of robot-frames (broadcast: 88%). Stands bumper
    text is 11-29 px and reads fine (77% named, 0 of 353 reads contradicting the final label),
    even though its AprilTags are too small. Tracks run at native resolution so their pixels
    match the poses.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(__file__).resolve().parents[1] / "data"
BROADCAST_DATA = ROOT / "broadcast" / "data"
HOMOGRAPHY_DATA = ROOT / "homography" / "data"
STEPS = ("phases", "homography", "tracks")
SYNC_RATE = 8000       # Hz; field cues are buzzers and horns, well under 4 kHz
SYNC_MAX_LAG_S = 15.0  # uploads of the same match start within seconds of each other


def sh(*args):
    print("\n>", "python", " ".join(str(a) for a in args), flush=True)
    subprocess.run([sys.executable, *map(str, args)], cwd=ROOT, check=True)


def read_json(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def angles_of(key):
    manifest = read_json(DATA / "multiview.json") or {}
    if key not in manifest:
        sys.exit(f"{key}: not in {DATA / 'multiview.json'}")
    return {a: v for a, v in manifest[key].items() if a != "broadcast"}


def stem(key, angle):
    return key if angle == "broadcast" else f"{key}_{angle}"


def video_of(key, angle) -> Path:
    return DATA / f"{stem(key, angle)}.mp4"


# ------------------------------------------------------------------------------------- steps

def step_phases(key, angle):
    sh("-m", "broadcast.run.detect_phases", "--video", video_of(key, angle), "--year", key[:4], "--save")


def step_homography(key, angle):
    v = video_of(key, angle)
    sh("-m", "broadcast.run.split_views", "--video", v, "--no-cache", "--n-frames", "60")
    sh("-m", "homography.run.detect_tags", "--video", v, "--n-frames", "40")
    sh("-m", "homography.run.solve_pose", "--video", v)


def step_tracks(key, angle):
    from better_sampling.match_data import match_teams, tba_session
    from mtmct.run.track_robots import battery_problem, run_match
    from ocr.run.team_scorer import TeamScorer
    from pipelines.run.match_grid import YOLO_CONF, YoloSpotter
    if problem := battery_problem():
        sys.exit(f"Not starting tracking: {problem}")
    spotter = YoloSpotter()
    run_match(stem(key, angle), video_of(key, angle), match_teams(tba_session(), key), spotter, TeamScorer())
    (DATA / f"{stem(key, angle)}_yolo_raw.json").write_text(json.dumps({"conf_used": YOLO_CONF,
                                                                        "frames": spotter.raw}))


def audio(path: Path, t0: float, dur: float) -> np.ndarray:
    raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{max(0.0, t0):.3f}", "-t", f"{dur:.3f}",
                          "-i", str(path), "-vn", "-ac", "1", "-ar", str(SYNC_RATE), "-f", "s16le", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.int16).astype(np.float32)


def gcc_phat(ref: np.ndarray, sig: np.ndarray, max_lag: int):
    """Lag (samples) of sig against ref and the peak's height over the median of the correlation.
    PHAT whitening keeps the commentary and crowd (loud, but different at every microphone) from
    swamping the shared field sounds."""
    n = 1 << int(np.ceil(np.log2(len(ref) + len(sig))))
    X = np.fft.rfft(ref, n) * np.conj(np.fft.rfft(sig, n))
    cc = np.fft.irfft(X / (np.abs(X) + 1e-9), n)
    cc = np.concatenate([cc[-max_lag:], cc[:max_lag + 1]])
    k = int(np.argmax(cc))
    return k - max_lag, float(cc[k] / (np.median(np.abs(cc)) + 1e-12))


def offset_over(key, angle, t0, dur, guess, search):
    """GCC-PHAT offset (t_broadcast - t_angle) over broadcast [t0, t0 + dur], searching +/- search
    seconds around guess, and the peak's height over the correlation's median."""
    ref = audio(video_of(key, "broadcast"), t0, dur)
    start = max(0.0, t0 - guess - search)  # audio() clamps the same way
    sig = audio(video_of(key, angle), start, dur + 2 * search)
    lag, peak = gcc_phat(ref, sig, int(2 * search * SYNC_RATE))
    # ref[i] (broadcast t0 + i/rate) matches sig[i - lag] (angle start + (i - lag)/rate)
    return t0 - start + lag / SYNC_RATE, peak


def step_sync(key):
    """Seconds to add to an angle's video time to get the broadcast's video time for the same
    instant: the median of GCC-PHAT offsets over 15 s windows of the broadcast's match window,
    each searched within 2 s of a whole-window estimate.

    Known limit, measured on 2026cmptx_sf12m1: the broadcast's field audio comes off the sound
    system while these cameras hear the arena through air, so the offset carries an acoustic delay
    that depends on which speaker or robot made the sound. FRC 1676's stands windows agreed to
    3 ms; FRC 1690's driver-station windows split into two clusters 0.12 s apart (~40 m of sound
    travel). Treat the result as good to ~0.1 s -- a robot covers ~0.4 m in that -- and refine it
    from the video if multi-camera tracking needs better. The field-cue offsets are kept beside it
    as a check; they agree only to ~0.3-1 s because each cue is located independently."""
    ref_phases = read_json(BROADCAST_DATA / f"{key}_phases.json")
    if not ref_phases:
        sys.exit(f"{key}: run match_grid first (sync needs the broadcast's phases)")
    ph = ref_phases["phases"]
    t0, t1 = ph["auto_start"] - 5.0, ph.get("match_end", ph["auto_start"] + 160.0) + 3.0
    out = {"reference": "broadcast", "definition": "t_broadcast = t_angle + offset_s", "angles": {}}
    for angle in angles_of(key):
        own = read_json(BROADCAST_DATA / f"{stem(key, angle)}_phases.json")
        cue = {c: round(ph[c] - own["phases"][c], 3) for c in ph if own and c in own["phases"]}
        guess = float(np.median(list(cue.values()))) if cue else 0.0
        whole, whole_peak = offset_over(key, angle, t0, t1 - t0, guess, SYNC_MAX_LAG_S)
        windows = [offset_over(key, angle, a, 15.0, whole, 2.0) for a in np.arange(t0, t1 - 15.0, 15.0)]
        offs = np.array([o for o, _ in windows])
        offset = float(np.median(offs))
        out["angles"][angle] = {
            "offset_s": round(offset, 3),
            "window_offsets_s": [round(float(o), 3) for o in offs],
            "window_iqr_s": round(float(np.subtract(*np.percentile(offs, [75, 25]))), 3),
            "whole_window_offset_s": round(whole, 3), "whole_window_peak_over_median": round(whole_peak, 1),
            "cue_offsets_s": cue,
        }
        print(f"  {angle}: offset {offset:+.3f}s  (15 s windows {offs.min():+.3f}..{offs.max():+.3f}; "
              f"whole window {whole:+.3f}; field cues {cue})", flush=True)
    (DATA / f"{key}_sync.json").write_text(json.dumps(out, indent=1))


# -------------------------------------------------------------------------------------- main

def outputs_exist(key, angle, step):
    from mtmct.run.track_robots import OUT_DIR as TRACKS_DIR
    s = stem(key, angle)
    return {
        "phases": lambda: (BROADCAST_DATA / f"{s}_phases.json").exists(),
        # an empty poses file is a finished run that found no pose (the stands angle)
        "homography": lambda: (HOMOGRAPHY_DATA / "detections" / f"{s}_poses.json").exists(),
        "tracks": lambda: (TRACKS_DIR / f"{s}.json").exists() and (DATA / f"{s}_yolo_raw.json").exists(),
    }[step]()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("match_key", help="TBA match key with an entry in pipelines/data/multiview.json")
    ap.add_argument("--angle", help="only this angle (default: every non-broadcast angle)")
    ap.add_argument("--redo", default="", help=f"comma-separated steps to run again ({', '.join(STEPS)}, "
                                               f"sync, or all)")
    args = ap.parse_args()
    redo = set(STEPS) | {"sync"} if args.redo == "all" else set(filter(None, args.redo.split(",")))
    if redo - set(STEPS) - {"sync"}:
        sys.exit(f"unknown step(s) {sorted(redo - set(STEPS) - {'sync'})}")
    key = args.match_key
    angles = angles_of(key)
    if args.angle:
        angles = {args.angle: angles[args.angle]}
    for angle in angles:
        for step in STEPS:
            if step in redo or not outputs_exist(key, angle, step):
                print(f"\n===== {angle}: {step}", flush=True)
                globals()[f"step_{step}"](key, angle)
            else:
                print(f"===== {angle}: {step}: output exists, skipped", flush=True)
    if "sync" in redo or not (DATA / f"{key}_sync.json").exists():
        print("\n===== sync", flush=True)
        step_sync(key)


if __name__ == "__main__":
    main()
