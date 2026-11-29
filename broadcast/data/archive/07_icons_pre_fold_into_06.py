#!/usr/bin/env python3
"""
Step 7 -- Icon identification: for every {alliance}_counter[i] role 06 named,
figure out which game-piece pictogram sits beside it.

Why this can't be done in 06 or by extending 02/05
-----------------------------------------------------
06 has zero pixel access on purpose -- everything it decides comes from
already-decoded JSON (02's region geometry, 05's digit-string timelines),
which is what keeps it cheap to rerun and easy to test. An icon's identity
isn't recoverable from either: a game-piece pictogram is STATIC for the
whole match (unlike the counter it labels, it never changes), and
02_detect_overlay's region finder only keeps pixels that change over time
-- see that file's docstring. So the icon square was never a candidate
region in the first place; there is nothing in 02's or 05's saved JSON to
read, no matter how far downstream you look.

So this step goes back to the video -- but narrowly. It already knows,
from 06's output, exactly which regions are counters and where they sit,
so it isn't hunting the whole frame blind the way the OLD (pre-rewrite) 02
tried to assign meaning from one frame and got 9 boxes wrong across 9
matches (see 02_detect_overlay.py's docstring). It only searches a small
window anchored to each counter's already-validated box, and only chooses
among a handful of officially-sourced templates (build_icon_templates.py)
-- not open-ended classification.

Algorithm
---------
1. For each blue_counter[i]/red_counter[i] region in <match>_match.json,
   grab one frame at the middle of the match window (the icon doesn't
   change, so which settled frame doesn't matter) and search a band beside
   the counter's box for a white square: near-white/low-saturation pixels
   (same test as build_icon_templates.py's find_white_square), opened with
   a small kernel to break thin bridges to NEIGHBOURING bright graphics --
   measured directly on match1: the raw white mask around its red counter
   connects the icon square to an unrelated yellow arrow and a rank-hand
   icon a few pixels away without this. Both LEFT and RIGHT of the counter
   are tried, not just one side: 06 already learned not to assume
   "left/right" from position alone (match6 has red on the left), no
   reason to assume it here either.
2. Candidates are filtered to roughly SQUARE (aspect 0.6-1.6) and large
   enough to not be noise, and rejected if their bounding box touches the
   search window's own edge (a real find sits with margin inside it; one
   that doesn't may be clipped by too-tight a window rather than genuinely
   small). The largest surviving candidate wins.
3. Crop inset by a couple px (past the antialiased blend ring at the true
   square's edge -- same lesson as build_icon_templates.py, just a smaller
   correction because these crops are smaller), threshold into a binary
   ink mask (per-image Otsu -- the icon renders in whichever alliance
   colour it sits on, so this deliberately never looks at colour).
4. Resize the crop's mask and every data/icon_templates/*.png to a common
   size and score by IoU. Best match wins IF it clears MIN_ICON_IOU AND
   beats the runner-up by MIN_ICON_MARGIN; otherwise this counter's icon is
   left unassigned with a reason, not guessed -- same "decline rather than
   name wrongly" rule 06 applies to its own roles. Both thresholds are
   measured, not swept: on match1 (fuel) and match3 (coral vs algae, both
   counters) the correct icon scored 0.565-0.789 and beat the runner-up by
   0.23-0.38; MIN_ICON_IOU=0.4 / MIN_ICON_MARGIN=0.15 sit comfortably under
   every measured correct case and above the measured wrong ones, but only
   4 real matches went into that measurement.

Output
------
data/<match>_icons.json:
{
  "match":..,
  "icons": {"r08": {"role":"red_counter[0]", "icon":"fuel", "iou":0.6,
                     "margin":0.26, "box":[x0,y0,x1,y1]},
            "r06": {"role":"red_counter[1]", "icon":null,
                     "reason":"no square candidate found either side"}}
}

Known limitations / unvalidated
--------------------------------
- MIN_ICON_IOU/MARGIN, the search window multipliers (SEARCH_WIDTH_MULT,
  SEARCH_HEIGHT_MULT), the aspect band and the opening kernel are all
  measured on exactly two matches (one 1-icon year, one 2-icon year) and
  not swept.
- The search frame is a single frame at the window midpoint. If a
  broadcast production changes/animates the icon mid-match (not observed
  in either match checked), this would silently sample whichever state
  happens to be on screen at that instant.
- No attempt is made to identify the icon of a counter that itself
  went unnamed by 06 (e.g. "unstable" or "static" kind) -- there is no box
  to anchor a search from.

Usage
-----
  python pipeline/07_icons.py --match match1 --save
"""

import argparse, json, pathlib, sys

import cv2
import numpy as np

import build_icon_templates as bit

ROOT = pathlib.Path(__file__).parent.parent
DATA_DIR = ROOT / "data"
TEMPLATES_DIR = DATA_DIR / "icon_templates"

# Same near-white test as build_icon_templates.py's find_white_square,
# duplicated (not imported) because the live-frame version needs a
# different cleanup step (opening, not closing -- see SEARCH_OPEN_KERNEL)
# applied to the SAME raw mask, and threading a flag through the shared
# function was less clear than two short functions.
WHITE_VAL_MIN = 160
WHITE_SAT_MAX = 40

# How far beside the counter box to search, in multiples of the counter
# box's own height. Measured on match1 (ch=22): the true icon square (50px)
# wasn't fully visible until pad_x >= ~6.4x and pad_y >= ~2.3x; both carry
# margin above that.
SEARCH_WIDTH_MULT = 8.0
SEARCH_HEIGHT_MULT = 2.0

# Breaks thin (1-2px) bridges between the icon square and a neighbouring
# bright graphic -- measured necessary on match1, where the raw mask
# connects the icon square to an unrelated yellow arrow a few px away.
SEARCH_OPEN_KERNEL = np.ones((3, 3), np.uint8)

# Candidate filtering: roughly square, not tiny (a stray text glyph or
# antialiasing fleck), and not implausibly large -- MAX_AREA_FRAC rejects a
# failure measured on match4: its counter sits close enough to the frame
# edge that the search window clips before reaching a colour boundary, and
# a bright background (empty bleacher seats) reads as more near-white
# pixels contiguous with the true icon square, merging into one component
# that fills the whole window (~14x a real icon's area there). A real icon
# square measured 2.7-3x counter_height**2 on match1; 6x leaves margin
# above that while still rejecting a window-filling blob.
ASPECT_LO, ASPECT_HI = 0.6, 1.6
MIN_AREA_FRAC = 0.5  # of counter_height ** 2
MAX_AREA_FRAC = 6.0

# Past the antialiased blend ring at the crop's edge -- see
# build_icon_templates.py's CROP_INSET for the same issue at a larger
# scale. Smaller here because these live crops are smaller (~45px vs the
# templates' ~60-100px).
CROP_INSET = 2

MATCH_SIZE = 64
MIN_ICON_IOU = 0.4
MIN_ICON_MARGIN = 0.15


def find_icon_square(frame, box, side):
    """-> (x, y, w, h) of the icon candidate in FRAME's own coordinates, or
    None. side is 'left' or 'right' of box."""
    x0, y0, x1, y1 = box
    ch = y1 - y0
    cy = (y0 + y1) // 2
    pad_x = int(ch * SEARCH_WIDTH_MULT)
    pad_y = int(ch * SEARCH_HEIGHT_MULT)
    sy0, sy1 = max(0, cy - pad_y), cy + pad_y
    if side == "left":
        sx0, sx1 = max(0, x0 - pad_x), x0
    else:
        sx0, sx1 = x1, x1 + pad_x
    search = frame[sy0:sy1, sx0:sx1]
    if search.size == 0:
        return None

    b, g, r = cv2.split(search.astype(np.int32))
    mx = np.maximum(np.maximum(b, g), r)
    mn = np.minimum(np.minimum(b, g), r)
    sat = mx - mn
    white = ((mx > WHITE_VAL_MIN) & (sat < WHITE_SAT_MAX)).astype(np.uint8) * 255
    opened = cv2.morphologyEx(white, cv2.MORPH_OPEN, SEARCH_OPEN_KERNEL)
    n, _, stats, _ = cv2.connectedComponentsWithStats(opened, 8)

    sh, sw = search.shape[:2]
    best = None
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if not (MIN_AREA_FRAC * ch * ch <= area <= MAX_AREA_FRAC * ch * ch):
            continue
        if not (ASPECT_LO <= w / h <= ASPECT_HI):
            continue
        if x == 0 or y == 0 or x + w == sw or y + h == sh:
            continue  # touches the search window's own edge -- possibly clipped
        if best is None or area > best[4]:
            best = (x, y, w, h, area)
    if best is None:
        return None
    x, y, w, h, _ = best
    return int(sx0 + x), int(sy0 + y), int(w), int(h)


def load_templates():
    templates = {}
    for f in sorted(TEMPLATES_DIR.glob("*.png")):
        if f.stem.startswith("_") or f.stem.endswith("_compare"):
            continue
        m = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
        templates[f.stem] = cv2.resize(m, (MATCH_SIZE, MATCH_SIZE), interpolation=cv2.INTER_NEAREST) > 0
    return templates


def match_icon(mask, templates):
    """-> (best_name, best_iou, margin) sorted by score, best first."""
    qm = cv2.resize(mask, (MATCH_SIZE, MATCH_SIZE), interpolation=cv2.INTER_NEAREST) > 0
    scores = []
    for name, tm in templates.items():
        inter = (qm & tm).sum()
        union = (qm | tm).sum()
        scores.append((name, inter / union if union else 0.0))
    scores.sort(key=lambda s: s[1], reverse=True)
    best_name, best_iou = scores[0]
    margin = best_iou - (scores[1][1] if len(scores) > 1 else 0.0)
    return best_name, best_iou, margin


def identify_icons(match: str) -> dict:
    match_path = DATA_DIR / f"{match}_match.json"
    doc = json.loads(match_path.read_text())
    counters = [r for r in doc["regions"]
                if r.get("role", "").endswith("]") and "_counter[" in r.get("role", "")]

    video_path = ROOT.parent / f"{match}.mp4"
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return {"match": match, "error": f"cannot open {video_path}"}
    fps = cap.get(cv2.CAP_PROP_FPS)
    mid = (doc["window"]["start_sec"] + doc["window"]["end_sec"]) / 2
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(mid * fps))
    ok, frame = cap.read()
    cap.release()
    if not ok:
        return {"match": match, "error": f"could not read frame at t={mid:.2f}s"}

    templates = load_templates()
    icons = {}
    for r in counters:
        box = r["box"]
        found, side_used = None, None
        for side in ("left", "right"):
            found = find_icon_square(frame, box, side)
            if found:
                side_used = side
                break
        if not found:
            icons[r["region"]] = {"role": r["role"], "icon": None,
                                   "reason": "no square candidate found either side"}
            continue

        x, y, w, h = found
        crop = frame[y + CROP_INSET:y + h - CROP_INSET, x + CROP_INSET:x + w - CROP_INSET]
        mask = bit.ink_mask(crop)
        name, iou, margin = match_icon(mask, templates)
        entry = {"role": r["role"], "box": [x, y, x + w, y + h], "side": side_used,
                 "iou": round(float(iou), 3), "margin": round(float(margin), 3)}
        if iou < MIN_ICON_IOU or margin < MIN_ICON_MARGIN:
            entry["icon"] = None
            entry["reason"] = f"best={name}@{iou:.2f} below MIN_ICON_IOU/MARGIN"
        else:
            entry["icon"] = name
        icons[r["region"]] = entry

    return {"match": match, "icons": icons}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--match", required=True)
    ap.add_argument("--save", action="store_true")
    args = ap.parse_args()

    result = identify_icons(args.match)
    if "error" in result:
        print(f"[error] {args.match}: {result['error']}", file=sys.stderr)
    else:
        for rid, e in result["icons"].items():
            if e["icon"]:
                print(f"[icon] {rid} {e['role']:<16} -> {e['icon']:<8} "
                      f"iou={e['iou']} margin={e['margin']} side={e['side']}", file=sys.stderr)
            else:
                print(f"[icon] {rid} {e['role']:<16} -> UNRESOLVED ({e['reason']})", file=sys.stderr)

    if args.save:
        out = DATA_DIR / f"{args.match}_icons.json"
        out.write_text(json.dumps(result, indent=2))
        print(f"[save] -> {out}", file=sys.stderr)
    else:
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
