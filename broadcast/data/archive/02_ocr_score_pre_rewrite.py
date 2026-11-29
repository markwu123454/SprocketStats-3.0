#!/usr/bin/env python3
"""
Step 2 -- Read the CG scoreboard overlay and emit an alliance score timeline.

The scorebug is a single global CG overlay (not per-camera -- confirmed by
inspecting a real frame), so this reads straight off the raw broadcast frame;
no need to run homography's view-split first.

Calibration
-----------
The crop box for each alliance's score digits varies by broadcast production
team (see README design notes), so it's hand-picked once per match/event via
`--calibrate` and cached, the same pattern homography uses for view layout
(data/profiles/) and CG-tag geometry.

  python pipeline/02_ocr_score.py --video match1.mp4 --calibrate

Opens two OpenCV ROI-selection windows in turn (blue box, then red box) on a
representative frame. Drag a box around just the digits -- as tight as
possible, since a tight crop makes OCR both more accurate and faster. Press
ENTER/SPACE to confirm each box, ESC to abort.

Extraction
----------
  python pipeline/02_ocr_score.py --video match1.mp4
  python pipeline/02_ocr_score.py --video match1.mp4 --phases data/match1_phases.json
  python pipeline/02_ocr_score.py --video match1.mp4 --start 10 --end 160 --interval 0.5

Samples frames every `--interval` seconds, crops both score boxes, and reads
digits with EasyOCR (digit-only allowlist). `--phases` reads a
pipeline/01_audio.py output to bound sampling to the actual match window
(auto_start..match_end + a small pad) instead of scanning the whole video,
including pre/post-match graphics where the scorebug may not even be showing
real values yet.

Two-pass smoothing, per the README design notes:
  1. Raw OCR pass: every sampled frame gets its own (possibly wrong/missing)
     reading.
  2. Smoothing pass: for each timestamp, take the mode of raw readings in a
     +/-SMOOTH_WINDOW window (rejects one-off misreads without needing a
     confidence score from the OCR engine itself), then clamp to be
     non-decreasing -- FRC alliance scores never go down mid-match, so any
     apparent decrease after smoothing is itself a misread, not a real event.

Known limitations
------------------
- EasyOCR is used instead of pytesseract/tesseract because this environment
  has no tesseract binary on PATH -- easyocr is a pure-Python/torch engine
  already installed here. Swap engines by replacing `read_digits()` if a
  project standardizes on tesseract later.
- Digit-only OCR can't distinguish "score box is genuinely blank/0" from
  "crop box is miscalibrated" -- a run producing mostly-empty readings is a
  calibration problem, re-run --calibrate.
- No attempt to read the match clock, RP ticker, or per-robot foul icons
  visible in the same overlay -- only the two alliance total-score fields.

Output: data/<match>_scores.jsonl -- one line per confirmed sample:
  {"frame": int, "t_sec": float, "blue_score": int, "red_score": int}

Install: pip install opencv-python numpy easyocr torch
"""

import argparse, json, pathlib, sys
from collections import Counter

import cv2
import numpy as np

ROOT     = pathlib.Path(__file__).parent.parent
DATA_DIR = ROOT / "data"
PROF_DIR = DATA_DIR / "profiles"

# Frames sampled this many seconds apart. FRC scores can only change in
# whole-point increments that persist for the rest of the match, so this
# doesn't need to be video-frame-rate fine -- it needs to be finer than the
# fastest realistic double-score gap, which is generously covered at 0.5s.
DEFAULT_INTERVAL_SEC = 0.5

# Seconds of pad added around --phases auto_start/match_end so the pre-match
# "0-0" state and the final score are both captured, not just clipped at the
# exact detected buzzer timestamps (which carry their own +/-tolerance).
PHASE_PAD_SEC = 3.0

# Smoothing window radius, in SAMPLES (not seconds) -- e.g. 3 at the default
# 0.5s interval covers +/-1.5s of real time, matching the README's "+/-3
# frames" design note in spirit (that note assumed frame-level sampling;
# this operates on OCR samples instead, which is the unit that actually
# matters for the mode-vote).
SMOOTH_WINDOW = 3

# Upscale factor applied to a cropped score box before OCR. Broadcast score
# digits are often only ~20-30px tall in the source frame -- too small for
# reliable OCR without magnification.
OCR_UPSCALE = 4


# ---------------------------------------------------------------------------
# Profile (crop box) cache
# ---------------------------------------------------------------------------

def profile_path(match_name: str) -> pathlib.Path:
    PROF_DIR.mkdir(parents=True, exist_ok=True)
    return PROF_DIR / f"{match_name}_scorebug.json"


def load_profile(match_name: str) -> dict | None:
    p = profile_path(match_name)
    if not p.exists():
        return None
    return json.loads(p.read_text())


def save_profile(match_name: str, blue_box, red_box, img_w: int, img_h: int):
    payload = {"blue_box": list(blue_box), "red_box": list(red_box),
              "img_w": img_w, "img_h": img_h}
    profile_path(match_name).write_text(json.dumps(payload, indent=2))
    print(f"[profile] saved -> {profile_path(match_name)}", file=sys.stderr)


def calibrate(video_path: pathlib.Path, match_name: str, frame_time: float):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        sys.exit(f"[error] cannot open {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_time * fps))
    ok, frame = cap.read()
    cap.release()
    if not ok:
        sys.exit(f"[error] could not read frame at t={frame_time}s")
    img_h, img_w = frame.shape[:2]

    print("[calibrate] drag a box around the BLUE score digits, then press ENTER", file=sys.stderr)
    bx, by, bw, bh = cv2.selectROI("blue score box (ENTER=confirm, ESC=abort)", frame, showCrosshair=True)
    cv2.destroyAllWindows()
    if bw == 0 or bh == 0:
        sys.exit("[error] blue box selection aborted")

    print("[calibrate] drag a box around the RED score digits, then press ENTER", file=sys.stderr)
    rx, ry, rw, rh = cv2.selectROI("red score box (ENTER=confirm, ESC=abort)", frame, showCrosshair=True)
    cv2.destroyAllWindows()
    if rw == 0 or rh == 0:
        sys.exit("[error] red box selection aborted")

    blue_box = (bx, by, bx + bw, by + bh)
    red_box  = (rx, ry, rx + rw, ry + rh)
    save_profile(match_name, blue_box, red_box, img_w, img_h)


# ---------------------------------------------------------------------------
# OCR
# ---------------------------------------------------------------------------

_READER = None


def get_reader():
    global _READER
    if _READER is None:
        import easyocr
        print("[ocr] loading EasyOCR digit reader ...", file=sys.stderr)
        _READER = easyocr.Reader(["en"], gpu=True)
    return _READER


def preprocess_crop(frame: np.ndarray, box: tuple) -> np.ndarray:
    x0, y0, x1, y1 = box
    crop = frame[y0:y1, x0:x1]
    if crop.size == 0:
        return crop
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, None, fx=OCR_UPSCALE, fy=OCR_UPSCALE, interpolation=cv2.INTER_CUBIC)
    # Otsu threshold -- scorebug digits are high-contrast (solid color text on
    # a solid color bar), so a global threshold works without per-frame tuning.
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return thresh


def read_digits(frame: np.ndarray, box: tuple) -> int | None:
    img = preprocess_crop(frame, box)
    if img.size == 0:
        return None
    reader = get_reader()
    results = reader.readtext(img, allowlist="0123456789", detail=1)
    if not results:
        return None
    # Multiple detections in one crop (shouldn't happen with a tight box, but
    # OCR sometimes splits digits) -- concatenate left-to-right by x position.
    results.sort(key=lambda r: r[0][0][0])
    text = "".join(r[1] for r in results)
    text = "".join(c for c in text if c.isdigit())
    if not text:
        return None
    return int(text)


# ---------------------------------------------------------------------------
# Smoothing
# ---------------------------------------------------------------------------

def smooth_and_clamp(raw: list[int | None]) -> list[int | None]:
    """
    Mode-vote over a +/-SMOOTH_WINDOW sample window, then clamp to
    non-decreasing. See module docstring for why both steps exist.
    """
    n = len(raw)
    voted = []
    for i in range(n):
        lo, hi = max(0, i - SMOOTH_WINDOW), min(n, i + SMOOTH_WINDOW + 1)
        window = [v for v in raw[lo:hi] if v is not None]
        if not window:
            voted.append(None)
            continue
        voted.append(Counter(window).most_common(1)[0][0])

    clamped = []
    held = None
    for v in voted:
        if v is None:
            clamped.append(held)
            continue
        if held is None or v >= held:
            held = v
        # else: v < held -- a misread dip, ignore and keep the held value
        clamped.append(held)
    return clamped


# ---------------------------------------------------------------------------
# Sampling window
# ---------------------------------------------------------------------------

def resolve_window(args, duration: float) -> tuple[float, float]:
    if args.phases:
        phases = json.loads(pathlib.Path(args.phases).read_text())["phases"]
        start = phases.get("auto_start", 0.0) - PHASE_PAD_SEC
        end = phases.get("match_end", duration) + PHASE_PAD_SEC
        return max(0.0, start), min(duration, end)
    return (args.start if args.start is not None else 0.0,
            args.end if args.end is not None else duration)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True, metavar="PATH")
    ap.add_argument("--calibrate", action="store_true",
                    help="interactively select score crop boxes and save profile")
    ap.add_argument("--calibrate-frame-time", type=float, default=60.0,
                    help="video timestamp (s) to grab for --calibrate (default: 60)")
    ap.add_argument("--phases", metavar="PATH",
                    help="pipeline/01_audio.py output; bounds sampling to the match window")
    ap.add_argument("--start", type=float, help="sampling start time (s), overridden by --phases")
    ap.add_argument("--end", type=float, help="sampling end time (s), overridden by --phases")
    ap.add_argument("--interval", type=float, default=DEFAULT_INTERVAL_SEC,
                    help=f"seconds between samples (default: {DEFAULT_INTERVAL_SEC})")
    args = ap.parse_args()

    video_path = pathlib.Path(args.video)
    if not video_path.exists():
        sys.exit(f"[error] video not found: {video_path}")
    match_name = video_path.stem

    if args.calibrate:
        calibrate(video_path, match_name, args.calibrate_frame_time)
        return

    profile = load_profile(match_name)
    if profile is None:
        sys.exit(f"[error] no scorebug profile for {match_name} -- run --calibrate first")
    blue_box = tuple(profile["blue_box"])
    red_box  = tuple(profile["red_box"])

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        sys.exit(f"[error] cannot open {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total_frames / fps

    start_sec, end_sec = resolve_window(args, duration)
    step_frames = max(1, int(round(args.interval * fps)))
    frame_indices = list(range(int(start_sec * fps), int(end_sec * fps), step_frames))
    print(f"[sample] {len(frame_indices)} frames over [{start_sec:.1f}, {end_sec:.1f}]s "
          f"(every {args.interval}s)", file=sys.stderr)

    t_secs, blue_raw, red_raw = [], [], []
    for idx in frame_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok:
            continue
        t_secs.append(idx / fps)
        blue_raw.append(read_digits(frame, blue_box))
        red_raw.append(read_digits(frame, red_box))
    cap.release()

    n_missed = sum(1 for v in blue_raw if v is None) + sum(1 for v in red_raw if v is None)
    if n_missed > len(blue_raw):  # more misses than one full alliance's worth
        print(f"[warn] {n_missed}/{2 * len(blue_raw)} readings failed to parse -- "
              f"check calibration with --calibrate", file=sys.stderr)

    blue_smooth = smooth_and_clamp(blue_raw)
    red_smooth  = smooth_and_clamp(red_raw)

    out_path = DATA_DIR / f"{match_name}_scores.jsonl"
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    n_written = 0
    with open(out_path, "w") as f:
        for idx, t_sec, blue, red in zip(frame_indices, t_secs, blue_smooth, red_smooth):
            if blue is None or red is None:
                continue
            f.write(json.dumps({"frame": idx, "t_sec": round(t_sec, 2),
                                "blue_score": blue, "red_score": red}) + "\n")
            n_written += 1
    print(f"[done] wrote {n_written} samples -> {out_path}", file=sys.stderr)


if __name__ == "__main__":
    main()
