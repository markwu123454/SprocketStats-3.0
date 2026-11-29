#!/usr/bin/env python3
"""
Diagnostic (not part of the numbered pipeline): raw, UNFILTERED per-frame
digit-classification reads for every overlay field, against
tools/build_templates.py's digit bank. Deliberately bypasses every defense
pipeline/03_extract.py applies:
  - no settle-detection gating (classifies EVERY decoded frame in the scan
    window, not just frames where FieldTracker._looks_changed says the crop
    has stabilized)
  - no jump-rejection
  - no jump-confirm-streak recovery
  - no low-confidence-driven anything, no dedup against the last accepted
    value

Purpose: answer a question raised directly in chat (2026-08-17) -- is
template-matching classification actually this fragile, or are
03_extract.py's defenses backstopping a rare edge case? This produces the
raw classifier signal at full temporal resolution so it can be plotted and
eyeballed per-match, per-field, without any of 03_extract.py's smoothing
hiding what the classifier is actually doing frame to frame.

Reuses tools/calibrate.py's build_trackers/segment_glyphs and
pipeline/03_extract.py's load_templates/classify_field/parse_value/
load_phases verbatim via importlib, same trick 03_extract.py itself uses
to reuse calibrate.py -- so the scan
window (lo/hi) and classification logic are IDENTICAL to production, only
the settle/jump/dedup gating is removed.

One gate IS kept, for tractability only, not correctness: a field is only
reclassified if its crop differs at all (calib._looks_changed) from the
IMMEDIATELY PREVIOUS frame -- not production's two-consecutive-frames-agree
settle check, just "don't burn a classify call on a byte-identical crop".
Since the overlay only actually redraws a field ~once/second while video
decodes at 30-60fps, most frames are pixel-identical to their predecessor
per field and would classify to the exact same (deterministic) answer
anyway -- skipping them changes nothing about what gets seen, just cost.
Every frame where the crop DID change -- including single-frame transients
that production's two-frame settle check would filter out -- still gets
classified and recorded here.

Output
------
data/raw_scan/<match>_raw_scan.json -- {"match", "fps", "hi_bound_source",
"lo", "hi", "reads": [...]}. Each read: {"frame", "t_sec", "field", "kind",
"raw", "value", "worst_glyph_score", "n_glyphs"}. One entry per (frame,
field) where segmentation found at least one glyph box -- frames where a
field's crop segmented to zero glyphs (blank/transition) are silently
skipped, since there's nothing to classify.

Usage
-----
  python broadcast/analysis/raw_scan.py --match match1
  python broadcast/analysis/raw_scan.py --all
"""

import argparse, importlib.util, json, pathlib, sys, time

import cv2

ROOT = pathlib.Path(__file__).parent.parent  # broadcast/
DATA_DIR = ROOT / "data"
OUT_DIR = DATA_DIR / "raw_scan"

ALL_MATCHES = ["match1", "match2", "match3", "match4", "match6", "match7", "match8", "match9", "match10"]


def _load(name: str, path: pathlib.Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


calib = _load("calibrate", ROOT / "tools" / "calibrate.py")
extract = _load("extract", ROOT / "pipeline" / "03_extract.py")


def scan_match(match: str) -> dict:
    boxes_path = DATA_DIR / f"{match}_overlay_boxes.json"
    video_path = ROOT.parent / f"{match}.mp4"
    boxes = json.loads(boxes_path.read_text())["boxes"]
    trackers = calib.build_trackers(boxes)
    bank = extract.load_templates()

    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    lo = int(total * extract.START_FRAC)
    frac_hi = int(total * extract.END_FRAC)

    # Same scan-boundary logic as 03_extract.extract_match -- see that
    # file's module docstring "Scan boundary" section. Kept identical so
    # this diagnostic covers exactly the window production actually reads.
    phases = extract.load_phases(match)
    hi, hi_source = frac_hi, f"frac({extract.END_FRAC})"
    if phases and phases.get("confidence") == "high":
        match_end_sec = phases.get("phases", {}).get("match_end")
        if match_end_sec is not None:
            phase_hi = int((match_end_sec + extract.TAIL_MARGIN_SEC) * fps)
            hi = min(frac_hi, phase_hi)
            hi_source = f"phase(match_end={match_end_sec}+{extract.TAIL_MARGIN_SEC}s)"

    reads = []
    prev_crop = {}  # t.name -> last frame's crop, for the change-gate above
    cap.set(cv2.CAP_PROP_POS_FRAMES, lo)
    t_start = time.time()
    for frame_idx in range(lo, hi):
        ok, frame = cap.read()
        if not ok:
            break
        for t in trackers:
            crop = frame[t.box[1]:t.box[3], t.box[0]:t.box[2]]
            if crop.size == 0:
                continue
            if not calib._looks_changed(prev_crop.get(t.name), crop):
                continue
            prev_crop[t.name] = crop
            glyph_boxes = calib.segment_glyphs(frame, t.box, t.polarity)
            templates = bank.get(t.kind, {})
            if not glyph_boxes or not templates:
                continue
            raw, worst = extract.classify_field(frame, glyph_boxes, templates, invert=(t.kind == "clock"))
            value = extract.parse_value(t.kind, raw)
            reads.append({
                "frame": frame_idx, "t_sec": round(frame_idx / fps, 3),
                "field": t.name, "kind": t.kind, "raw": raw, "value": value,
                "worst_glyph_score": round(worst, 4), "n_glyphs": len(glyph_boxes),
            })
        if (frame_idx - lo) % 1000 == 0:
            pct = 100 * (frame_idx - lo) / max(1, hi - lo)
            print(f"[scan] {match}: frame {frame_idx}/{hi} ({pct:.0f}%), {len(reads)} reads, "
                  f"{time.time() - t_start:.0f}s elapsed", file=sys.stderr)
    cap.release()
    return {"match": match, "fps": fps, "hi_bound_source": hi_source, "lo": lo, "hi": hi, "reads": reads}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--match")
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()
    if not args.match and not args.all:
        sys.exit("[error] pass --match <name> or --all")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    matches = ALL_MATCHES if args.all else [args.match]
    for m in matches:
        boxes_path = DATA_DIR / f"{m}_overlay_boxes.json"
        if not boxes_path.exists():
            print(f"[skip] {m}: no {boxes_path.name}", file=sys.stderr)
            continue
        result = scan_match(m)
        out_path = OUT_DIR / f"{m}_raw_scan.json"
        out_path.write_text(json.dumps(result))
        print(f"[save] {m}: {len(result['reads'])} raw reads -> {out_path}", file=sys.stderr)


if __name__ == "__main__":
    main()
