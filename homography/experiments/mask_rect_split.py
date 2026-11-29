#!/usr/bin/env python3
"""
Experiment: classify every pixel as camera-content or not (a mask), then
fit rectangles to the mask's connected components -- instead of
00_split_views.py's guillotine (every separator must span the full strip)
or motion_corr_split.py's pairwise grid-edge clustering (one wrong
same-feed edge decision lets union-find transitivity weld two real views
into one blob -- the suspected cause of that approach's match1 miss).

A binary mask sidesteps the transitivity failure mode by construction: a
misclassified pixel dents one region's boundary, it can't bridge two
separate regions together the way a bad pairwise edge decision can. It does
NOT solve a genuinely zero-gap composite (two feeds stitched with no static
pixels anywhere between them) -- there is nothing there to cut on. Confirmed
on match7/8 (Texas): swept OPEN_KERNEL_PX from 3-31px and the main region
never drops below ~68% of the frame with nothing else clearing 0.4% -- no
gap exists in the temporal-range signal at any noise-filtering scale, so
this is a real structural limit for that layout family, not a tuning gap.

Algorithm
---------
1. Reuse 00_split_views.py's accumulate_range (temporal max-min per pixel)
   -- already validated: static CG ~0-5, camera content ~30+.
2. Threshold at STATIC_THRESHOLD -> raw binary mask.
3. Morphological OPEN only (drop speckle noise) -- see OPEN_KERNEL_PX's
   comment for why CLOSE is deliberately not used.
4. cv2.connectedComponentsWithStats -> one blob per surviving region,
   bounding-box each, drop anything under MIN_VIEW_FRACTION.
5. Reuse exclude_cg_regions (color-histogram entropy) to drop any surviving
   blob that's actually a CG graphic with enough temporal variance to pass
   the mask (a rotating sponsor panel, a ticking clock digit) -- content
   classification is orthogonal to the mask-vs-guillotine question, no
   reason to reimplement it.

Result on match1: a clean 3-way split (main 67%, two side cams ~16% each) --
a real improvement over the guillotine's slightly-off boxes. Texas
(match7/8) still collapses to one region per the structural limit above;
the intended handling is NOT to force a split there -- report "no split
found", pass the whole frame through as one view, and let downstream
validation (homography reprojection / tag-count sanity -- not yet built,
see conversation history) flag it as degraded rather than guess.

Usage
-----
  python homography/experiments/mask_rect_split.py --video match1.mp4 --viz
  python homography/experiments/mask_rect_split.py --video match7.mp4 --viz --json out.json

Install: pip install opencv-python numpy
"""
import argparse, importlib.util, json, pathlib, sys
import numpy as np
import cv2

_PIPELINE_DIR = pathlib.Path(__file__).parent.parent / "pipeline"
_OUT_DIR = pathlib.Path(__file__).parent / "out"


def _load_split_views_module():
    spec = importlib.util.spec_from_file_location(
        "split_views_baseline", _PIPELINE_DIR / "00_split_views.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_base = _load_split_views_module()

# --- tunables ---------------------------------------------------------
STATIC_THRESHOLD  = _base.STATIC_THRESHOLD    # 12, same bar the guillotine uses for its 1D profiles
MIN_VIEW_FRACTION = _base.MIN_VIEW_FRACTION   # 0.08
# CLOSE is deliberately NOT used. Measured on match1: the RAW per-pixel
# threshold mask, before any morphology, is already ONE connected component
# spanning the full frame (1.67M/2.07M px, 8-connectivity) -- individual
# noise pixels (compression flicker, anti-aliased text edges) along the
# scoreboard bar already form a connecting path with no help from closing.
# CLOSE only ever made this worse (larger kernel -> bigger single blob).
# OPEN alone breaks that noise-path (a 1-2px-wide diagonal chain of stray
# foreground pixels has no interior to survive erosion) while leaving the
# real regions -- large by construction -- intact: match1 goes from one
# 1920x1080 blob to 3 separate regions (main 67%, two side cams ~16% each)
# at any open size from 5-25px. Real motion gaps inside one camera view
# (a momentarily-still patch) turned out not to need bridging in practice --
# see rects_from_mask's `fill` stat for how solid each surviving box is.
#
# Kernel size is a real per-video tradeoff (match1 splits cleanly from 5px;
# match2 stays fully merged until ~19px), and the two failure directions are
# NOT equally bad: a too-small kernel risks leaving two real cameras merged
# into one box (unacceptable -- see conversation history), while a
# too-large kernel only costs a few px of CG bleeding into a box edge
# (acceptable). So default HIGH rather than splitting the difference --
# 19px fixes match2 at the cost of match1's main view starting a few px
# into the scorebar instead of at y=0, which is a fine trade given the above.
OPEN_KERNEL_PX  = 19

# --- entropy refinement (default OFF -- see conversation history) -------
# Tried fusing _color_entropy (already validated for whole-region CG
# exclusion in exclude_cg_regions) in at grid-cell granularity, requiring
# BOTH temporal activity AND high color diversity for a cell to count as
# camera. Made things worse, not better: entropy is only a reliable signal
# at whole-region scale, where a real camera view has enough content
# diversity to read as "not CG". At a 24px cell, plenty of genuine footage
# (a patch of gray carpet, a cluster of same-colored game pieces) is just as
# locally flat as a CG graphic -- so ANDing it in erased large chunks of
# real camera content along with the separator noise it was meant to fix.
# Kept here, default off, in case a coarser cell size is worth revisiting.
ENTROPY_CELL_PX      = 24
ENTROPY_MAX_FRAMES    = 16    # subsample for speed -- entropy doesn't need per-frame precision
ENTROPY_THRESHOLD     = _base.CG_ENTROPY_THRESHOLD   # 6.0, same bar exclude_cg_regions uses


def threshold_mask(range_img: np.ndarray, static_threshold: float = STATIC_THRESHOLD) -> np.ndarray:
    """Raw per-pixel binary mask, 255 = camera content, 0 = static CG -- before
    entropy refinement or morphology, so a caller can refine it first."""
    return (range_img > static_threshold).astype(np.uint8) * 255


def apply_morphology(raw: np.ndarray, open_px: int = OPEN_KERNEL_PX) -> np.ndarray:
    open_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_px, open_px))
    return cv2.morphologyEx(raw, cv2.MORPH_OPEN, open_k)


def entropy_refine(raw_mask: np.ndarray, bgrs: list[np.ndarray],
                   cell_px: int = ENTROPY_CELL_PX, max_frames: int = ENTROPY_MAX_FRAMES,
                   entropy_threshold: float = ENTROPY_THRESHOLD) -> np.ndarray:
    """
    Force any grid cell with low color-histogram entropy to background,
    regardless of what the raw (pre-morphology) range mask said -- run
    BEFORE close/open so a real separator's low-entropy pixels never get
    bridged over in the first place.
    """
    h, w = raw_mask.shape
    cols, rows = w // cell_px, h // cell_px
    sample = bgrs if len(bgrs) <= max_frames else bgrs[::max(1, len(bgrs) // max_frames)]

    refined = raw_mask.copy()
    for r in range(rows):
        y0, y1 = r * cell_px, (r + 1) * cell_px
        for c in range(cols):
            x0, x1 = c * cell_px, (c + 1) * cell_px
            if not np.any(raw_mask[y0:y1, x0:x1]):
                continue   # already background by range -- entropy can't help here
            ent = _base._color_entropy(sample, [x0, y0, x1, y1])
            if ent < entropy_threshold:
                refined[y0:y1, x0:x1] = 0
    return refined


def rects_from_mask(mask: np.ndarray, min_fraction: float = MIN_VIEW_FRACTION) -> list[dict]:
    h, w = mask.shape
    total = h * w
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    rects = []
    for lbl in range(1, n_labels):  # 0 = background
        x0, y0, bw, bh, area_px = stats[lbl]
        x1, y1 = x0 + bw, y0 + bh
        box_area = bw * bh
        if box_area / total < min_fraction:
            continue
        fill = area_px / box_area   # how rectangular the blob actually is
        rects.append({"box": [int(x0), int(y0), int(x1), int(y1)],
                      "area": int(box_area), "fraction": round(box_area / total, 3),
                      "fill": round(float(fill), 2)})
    rects.sort(key=lambda r: -r["area"])
    return rects


def split_views_mask(video_path: str, n_frames: int = 120,
                     start_frac: float = 0.25, end_frac: float = 0.75,
                     static_threshold: float = STATIC_THRESHOLD,
                     min_fraction: float = MIN_VIEW_FRACTION,
                     use_entropy_refine: bool = False) -> dict:
    grays, bgrs, ref_bgr = _base.sample_video_frames(video_path, n=n_frames,
                                                      start_frac=start_frac, end_frac=end_frac)
    if not grays:
        sys.exit(f"[error] no frames sampled from {video_path}")
    img_h, img_w = grays[0].shape

    range_img = _base.accumulate_range(grays)
    raw_mask = threshold_mask(range_img, static_threshold)
    if use_entropy_refine:
        raw_mask = entropy_refine(raw_mask, bgrs)
    mask = apply_morphology(raw_mask)
    rects = rects_from_mask(mask, min_fraction)
    rects, excluded_cg = _base.exclude_cg_regions(rects, bgrs)
    views = _base.label_views(rects, img_w, img_h)

    return {
        "views": views,
        "excluded_cg": excluded_cg,
        "img_w": img_w, "img_h": img_h,
        "n_frames_sampled": len(grays),
        "_ref_bgr": ref_bgr,
        "_mask": mask,
        "_range_img": range_img,
    }


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------
_COLORS = [
    (0, 230, 0), (0, 160, 255), (255, 200, 0), (0, 100, 200), (200, 100, 255),
    (0, 220, 220), (150, 150, 255),
]


def visualize(ref_bgr: np.ndarray, mask: np.ndarray, range_img: np.ndarray, views: list[dict]) -> np.ndarray:
    h, w = ref_bgr.shape[:2]

    range_vis = np.clip(range_img / max(1.0, range_img.max()) * 255, 0, 255).astype(np.uint8)
    range_vis = cv2.cvtColor(range_vis, cv2.COLOR_GRAY2BGR)

    mask_vis = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    mask_vis[:, :, 1] = np.where(mask > 0, 200, 0)   # tint foreground green-ish
    mask_vis[:, :, 0] = 0

    boxed = ref_bgr.copy()
    for i, v in enumerate(views):
        x0, y0, x1, y1 = v["box"]
        color = _COLORS[i % len(_COLORS)]
        cv2.rectangle(boxed, (x0, y0), (x1, y1), color, 2)
        cv2.putText(boxed, f"{v['name']} {v['fraction']:.0%} fill={v.get('fill', '?')}",
                    (x0 + 6, y0 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)
    cv2.putText(boxed, f"views={len(views)}", (8, h - 8),
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)

    scale = 0.4
    panels = [range_vis, mask_vis, boxed]
    resized = [cv2.resize(p, (int(w * scale), int(h * scale))) for p in panels]
    return np.hstack(resized)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True)
    ap.add_argument("--n-frames", type=int, default=120)
    ap.add_argument("--start-frac", type=float, default=0.25)
    ap.add_argument("--end-frac", type=float, default=0.75)
    ap.add_argument("--static-threshold", type=float, default=STATIC_THRESHOLD)
    ap.add_argument("--min-fraction", type=float, default=MIN_VIEW_FRACTION)
    ap.add_argument("--no-entropy-refine", action="store_true",
                    help="disable per-cell entropy refinement (see module docstring)")
    ap.add_argument("--viz", action="store_true")
    ap.add_argument("--viz-out", metavar="PATH")
    ap.add_argument("--json", metavar="PATH")
    args = ap.parse_args()

    result = split_views_mask(
        args.video, n_frames=args.n_frames, start_frac=args.start_frac, end_frac=args.end_frac,
        static_threshold=args.static_threshold, min_fraction=args.min_fraction,
        use_entropy_refine=not args.no_entropy_refine)

    views = result["views"]
    print(f"[split] {pathlib.Path(args.video).stem}: views={[v['name'] for v in views]}", file=sys.stderr)
    for v in views:
        print(f"  {v['name']}: box={v['box']} fraction={v['fraction']} fill={v.get('fill')}", file=sys.stderr)
    if result["excluded_cg"]:
        print(f"  excluded (CG-like): {result['excluded_cg']}", file=sys.stderr)

    if args.json:
        payload = {k: v for k, v in result.items() if not k.startswith("_")}
        pathlib.Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        pathlib.Path(args.json).write_text(json.dumps(payload, indent=2))
        print(f"[json] -> {args.json}", file=sys.stderr)

    if args.viz:
        vis = visualize(result["_ref_bgr"], result["_mask"], result["_range_img"], views)
        out = args.viz_out or str(_OUT_DIR / (pathlib.Path(args.video).stem + "_maskrect.jpg"))
        pathlib.Path(out).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(out, vis)
        print(f"[viz] -> {out}", file=sys.stderr)


if __name__ == "__main__":
    main()
