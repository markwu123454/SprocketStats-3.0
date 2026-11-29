#!/usr/bin/env python3
"""
Experiment: split composited broadcast frames into camera views by clustering
a coarse grid of cells on motion/content signals, instead of the guillotine
row/column cuts in pipeline/00_split_views.py.

See homography/docs/view_split_approaches.md for the problem statement, why
this alternative was tried, and results across match1-10.

Algorithm
---------
1. Sample N frames from the video's middle portion.
2. Downsample every frame to a coarse grid (mean-pool each cell) -- a
   per-cell temporal brightness signal, without ever holding full-res frames
   for the whole run.
3. For every pair of grid-adjacent cells, decide whether they belong to the
   same camera feed using two signals -- the same two signals
   00_split_views.py's (unwired) _seam_is_independent /
   _seam_content_dissimilarity already validated for candidate seam LINES,
   generalized here to every grid EDGE instead:
     - temporal independence: correlation of frame-to-frame brightness
       DELTA between the two cells. Two patches of the same feed share
       exposure/encoder-driven fluctuation; two different feeds don't.
     - static content dissimilarity: mean color distance between the two
       cells' time-averaged appearance -- a real cut has visually unrelated
       content on either side; a smooth scene (or a strong internal edge
       like a field line) doesn't.
   An edge is a real feed boundary if EITHER signal fires: temporal
   independence turned out to be the reliable one in practice (see
   CORR_THRESHOLD below and view_split_approaches.md) and does almost all
   the work; color dissimilarity is OR'd in, at a stricter threshold, to
   catch a strong unambiguous color jump independence might miss. The
   original design required BOTH to agree (matching how
   _filter_seam_lines uses the two signals for line candidates), but that
   turned out to be the wrong combination here -- see the module's "Known
   limitation" note and the results doc for why.
4. Union-find over the grid using that per-edge decision -- connected
   components are candidate views. No guillotine constraint: a boundary
   only needs to be true where two cells are actually adjacent, so a
   partial-span seam (Texas-style edge-to-edge compositing, no full-width/
   height separator) needs no special case, unlike 00_split_views.py's
   row/column strip cuts.
5. Absorb small stray components into whichever neighboring component they
   share the most border with -- real motion noise can locally decorrelate
   a cell or two inside one genuine view; this is the same problem
   00_split_views.py's _merge_undersized_segments handles for guillotine
   strips, adapted to a graph instead of a 1D sequence.
6. Bounding-box each surviving component, drop anything under
   MIN_VIEW_FRACTION, then reuse 00_split_views.py's exclude_cg_regions
   (color-histogram entropy) to drop CG panels -- that step is about pixel
   content, not geometry, so there is no reason to reimplement it here.

Known limitation (inherited from the temporal-independence signal itself --
see 00_split_views.py's SEAM_CORR_MAX comment): two grid cells within ONE
locked wide shot can be both temporally uncorrelated (independent local
motion -- a robot on one side of the field, empty carpet on the other) and
visually different (grass/carpet vs. stands) without being different feeds.
Nothing in this script can tell that apart from a real cut; watch for a
single real view getting fragmented as the main failure mode.

Usage
-----
  python homography/experiments/motion_corr_split.py --video match1.mp4 --viz
  python homography/experiments/motion_corr_split.py --video match1.mp4 --json out.json

Install: pip install opencv-python numpy
"""

import argparse, importlib.util, json, pathlib, sys
import numpy as np
import cv2

_PIPELINE_DIR = pathlib.Path(__file__).parent.parent / "pipeline"
_OUT_DIR = pathlib.Path(__file__).parent / "out"


def _load_split_views_module():
    """00_split_views.py can't be `import`ed by its filename (leading digit),
    so load it by path. Reused for sample_video_frames (identical sampling
    to the baseline, so results are comparable) and exclude_cg_regions (CG
    classification is a content question, not a splitting-algorithm one)."""
    spec = importlib.util.spec_from_file_location(
        "split_views_baseline", _PIPELINE_DIR / "00_split_views.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_base = _load_split_views_module()

# --- tunables ---------------------------------------------------------
CELL_PX               = 48    # grid cell size in original-resolution pixels
CORR_THRESHOLD         = 0.45  # below this, frame-to-frame delta is "independent" (mirrors SEAM_CORR_MAX).
                               # Primary signal -- on match1 this alone gave a clean 100%-coverage cut
                               # at the real horizontal seam and near-0% false coverage everywhere else
                               # (see homography/docs/view_split_approaches.md). Requiring color
                               # dissimilarity to ALSO cross a threshold at every edge (the original,
                               # more cautious design) turned out to be the bottleneck: real-seam edges
                               # routinely have unremarkable average color on each side, so AND-combining
                               # left gaps in the cut that union-find bridged straight through.
COLOR_DISSIM_THRESHOLD = 0.20  # OR'd in as a secondary trigger for a strong, unambiguous color jump --
                               # deliberately stricter than the old AND-threshold so it only fires on
                               # clear cases instead of adding noise back in.
MIN_VIEW_FRACTION      = _base.MIN_VIEW_FRACTION   # 0.08, same bar as the baseline
SMALL_ISLAND_CELLS     = 6     # components with fewer cells than this always get absorbed into a neighbor
SPATIAL_SMOOTH_PX      = 3     # box-blur each frame's delta map this many cells before correlating -- a
                               # single cell's raw brightness delta is dominated by local motion noise
                               # (ball/robot passing through), which sinks same-feed correlation to near
                               # zero almost everywhere and makes it indistinguishable from a real seam.
                               # Blurring first (same idea as _activity_seam_segments' directional smoothing,
                               # applied in both directions instead of one) raised in-view corr_down from a
                               # ~0.03-0.15 noise floor to ~0.6-0.9 on match1, while the real seam stayed low
                               # (~0.24) -- without it this whole approach collapses every match to one blob.
SEAM_SMOOTH_CELLS       = 5     # additionally smooth corr/dissim along the seam direction before thresholding


# ---------------------------------------------------------------------------
# Grid signals
# ---------------------------------------------------------------------------

def build_grid_signals(grays: list[np.ndarray], bgrs: list[np.ndarray], cell_px: int):
    """
    Mean-pool every sampled frame down to a (rows, cols) grid.
    Returns:
      gray_signal: (N, rows, cols) float32 -- per-cell brightness per frame
      mean_color:  (rows, cols, 3) float32 -- per-cell time-averaged BGR, [0,1]
      rows, cols
    """
    h, w = grays[0].shape
    cols, rows = w // cell_px, h // cell_px
    gw, gh = cols * cell_px, rows * cell_px  # crop to a whole number of cells

    gray_signal = np.empty((len(grays), rows, cols), dtype=np.float32)
    color_acc = np.zeros((rows, cols, 3), dtype=np.float64)
    for i, (g, c) in enumerate(zip(grays, bgrs)):
        pooled = cv2.resize(g[:gh, :gw], (cols, rows), interpolation=cv2.INTER_AREA)
        gray_signal[i] = pooled
        color_pooled = cv2.resize(c[:gh, :gw], (cols, rows), interpolation=cv2.INTER_AREA)
        color_acc += color_pooled.astype(np.float64)
    mean_color = (color_acc / len(bgrs) / 255.0).astype(np.float32)
    return gray_signal, mean_color, rows, cols


def _zscore_deltas(gray_signal: np.ndarray, spatial_smooth: int = SPATIAL_SMOOTH_PX) -> np.ndarray:
    """
    Frame-to-frame delta per cell, box-blurred spatially (see
    SPATIAL_SMOOTH_PX) then z-scored so a plain dot product gives the
    Pearson correlation between any two cells' delta signals.
    """
    delta = np.diff(gray_signal, axis=0)                       # (N-1, rows, cols)
    if spatial_smooth > 1:
        delta = np.stack([cv2.blur(d, (spatial_smooth, spatial_smooth)) for d in delta])
    n = delta.shape[0]
    flat = delta.reshape(n, -1)                                  # (N-1, rows*cols)
    mean = flat.mean(axis=0, keepdims=True)
    std = flat.std(axis=0, keepdims=True)
    std[std < 1e-6] = 1e-6
    return (flat - mean) / std                                   # (N-1, rows*cols)


def _smooth_along_seam(arr: np.ndarray, axis: int, k: int = SEAM_SMOOTH_CELLS) -> np.ndarray:
    """Box-blur along the seam's own direction only -- a real seam is
    roughly constant along its length, so this reinforces it while
    cancelling cell-to-cell noise (same trick as _activity_seam_segments'
    directional smoothing in 00_split_views.py)."""
    ksize = (k, 1) if axis == 1 else (1, k)   # axis=1 (down-edges): seam runs along columns
    return cv2.blur(arr.astype(np.float32), ksize)


def edge_signals(gray_signal: np.ndarray, mean_color: np.ndarray, rows: int, cols: int):
    """
    Per-edge (temporal correlation, color dissimilarity) for every
    right-neighbor and down-neighbor pair in the grid.
    Returns corr_right, dissim_right (rows, cols-1) and corr_down, dissim_down (rows-1, cols).
    """
    z = _zscore_deltas(gray_signal).reshape(-1, rows, cols)       # (N-1, rows, cols)
    n = z.shape[0]

    corr_right = (z[:, :, :-1] * z[:, :, 1:]).sum(axis=0) / n
    corr_down = (z[:, :-1, :] * z[:, 1:, :]).sum(axis=0) / n

    diff_right = mean_color[:, :-1, :] - mean_color[:, 1:, :]
    dissim_right = np.sqrt((diff_right ** 2).sum(axis=-1)) / np.sqrt(3)
    diff_down = mean_color[:-1, :, :] - mean_color[1:, :, :]
    dissim_down = np.sqrt((diff_down ** 2).sum(axis=-1)) / np.sqrt(3)

    # right-edges run vertically (seam direction = down, axis=0); down-edges run horizontally (seam
    # direction = across, axis=1)
    corr_right = _smooth_along_seam(corr_right, axis=0)
    dissim_right = _smooth_along_seam(dissim_right, axis=0)
    corr_down = _smooth_along_seam(corr_down, axis=1)
    dissim_down = _smooth_along_seam(dissim_down, axis=1)

    return corr_right, dissim_right, corr_down, dissim_down


# ---------------------------------------------------------------------------
# Union-find clustering
# ---------------------------------------------------------------------------

class _UnionFind:
    def __init__(self, n):
        self.parent = list(range(n))

    def find(self, i):
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def union(self, i, j):
        ri, rj = self.find(i), self.find(j)
        if ri != rj:
            self.parent[ri] = rj


def cluster_grid(rows: int, cols: int, corr_right, dissim_right, corr_down, dissim_down,
                 corr_threshold: float = CORR_THRESHOLD,
                 color_dissim_threshold: float = COLOR_DISSIM_THRESHOLD) -> np.ndarray:
    """
    Union every grid-adjacent cell pair unless BOTH signals agree it's a
    real feed boundary (independent motion AND dissimilar content).
    Returns a (rows, cols) int array of component ids (0..k-1, not
    necessarily in any particular order).
    """
    uf = _UnionFind(rows * cols)

    def cell(r, c):
        return r * cols + c

    for r in range(rows):
        for c in range(cols - 1):
            is_boundary = corr_right[r, c] < corr_threshold or dissim_right[r, c] > color_dissim_threshold
            if not is_boundary:
                uf.union(cell(r, c), cell(r, c + 1))
    for r in range(rows - 1):
        for c in range(cols):
            is_boundary = corr_down[r, c] < corr_threshold or dissim_down[r, c] > color_dissim_threshold
            if not is_boundary:
                uf.union(cell(r, c), cell(r + 1, c))

    labels = np.array([uf.find(cell(r, c)) for r in range(rows) for c in range(cols)])
    return labels.reshape(rows, cols)


def _component_cells(label_grid: np.ndarray) -> dict:
    """{label: [(r,c), ...]} for every connected component."""
    comps: dict = {}
    rows, cols = label_grid.shape
    for r in range(rows):
        for c in range(cols):
            comps.setdefault(int(label_grid[r, c]), []).append((r, c))
    return comps


def _absorb_small_islands(label_grid: np.ndarray, min_cells: int = SMALL_ISLAND_CELLS) -> np.ndarray:
    """
    Merge components smaller than `min_cells` into whichever
    grid-adjacent neighboring component they share the most border with.
    Iterates until no further merges happen (a chain of small islands can
    need more than one pass to fully absorb).
    """
    rows, cols = label_grid.shape
    grid = label_grid.copy()
    for _ in range(6):  # small fixed cap; converges in practice well before this
        comps = _component_cells(grid)
        sizes = {lbl: len(cells) for lbl, cells in comps.items()}
        small = [lbl for lbl, sz in sizes.items() if sz < min_cells]
        if not small or len(comps) == 1:
            break
        changed = False
        for lbl in small:
            neighbor_votes: dict = {}
            for r, c in comps[lbl]:
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < rows and 0 <= nc < cols:
                        nlbl = int(grid[nr, nc])
                        if nlbl != lbl:
                            neighbor_votes[nlbl] = neighbor_votes.get(nlbl, 0) + 1
            if not neighbor_votes:
                continue
            best = max(neighbor_votes, key=lambda k: (neighbor_votes[k], sizes.get(k, 0)))
            for r, c in comps[lbl]:
                grid[r, c] = best
            changed = True
        if not changed:
            break
    return grid


# ---------------------------------------------------------------------------
# Cells -> rectangles
# ---------------------------------------------------------------------------

def rects_from_grid(label_grid: np.ndarray, cell_px: int, img_w: int, img_h: int,
                    min_fraction: float = MIN_VIEW_FRACTION) -> list[dict]:
    """
    Bounding-box every surviving component. `fill` reports what fraction of
    the bounding box the component's own cells actually cover -- a real
    rectangular camera view should score close to 1.0; a low fill means the
    component is a ragged blob and the clustering probably confused two
    regions (see module docstring's known limitation).
    """
    total = img_w * img_h
    comps = _component_cells(label_grid)
    rects = []
    for lbl, cells in comps.items():
        rs = [r for r, c in cells]
        cs = [c for r, c in cells]
        r0, r1 = min(rs), max(rs) + 1
        c0, c1 = min(cs), max(cs) + 1
        x0, y0, x1, y1 = c0 * cell_px, r0 * cell_px, c1 * cell_px, r1 * cell_px
        x1, y1 = min(x1, img_w), min(y1, img_h)
        area = (x1 - x0) * (y1 - y0)
        if area / total < min_fraction:
            continue
        fill = len(cells) / ((r1 - r0) * (c1 - c0))
        rects.append({"box": [x0, y0, x1, y1], "area": area,
                      "fraction": round(area / total, 3), "fill": round(fill, 2)})
    rects.sort(key=lambda r: -r["area"])
    return rects


# ---------------------------------------------------------------------------
# End-to-end
# ---------------------------------------------------------------------------

def split_views_motion_corr(video_path: str, n_frames: int = 120,
                            start_frac: float = 0.25, end_frac: float = 0.75,
                            cell_px: int = CELL_PX,
                            corr_threshold: float = CORR_THRESHOLD,
                            color_dissim_threshold: float = COLOR_DISSIM_THRESHOLD,
                            min_fraction: float = MIN_VIEW_FRACTION) -> dict:
    grays, bgrs, ref_bgr = _base.sample_video_frames(video_path, n=n_frames,
                                                      start_frac=start_frac, end_frac=end_frac)
    if not grays:
        sys.exit(f"[error] no frames sampled from {video_path}")
    img_h, img_w = grays[0].shape

    gray_signal, mean_color, rows, cols = build_grid_signals(grays, bgrs, cell_px)
    corr_right, dissim_right, corr_down, dissim_down = edge_signals(gray_signal, mean_color, rows, cols)
    label_grid = cluster_grid(rows, cols, corr_right, dissim_right, corr_down, dissim_down,
                              corr_threshold, color_dissim_threshold)
    label_grid = _absorb_small_islands(label_grid)

    rects = rects_from_grid(label_grid, cell_px, img_w, img_h, min_fraction)
    rects, excluded_cg = _base.exclude_cg_regions(rects, bgrs)
    views = _base.label_views(rects, img_w, img_h)

    return {
        "views": views,
        "excluded_cg": excluded_cg,
        "img_w": img_w, "img_h": img_h,
        "n_frames_sampled": len(grays),
        "grid": {"rows": rows, "cols": cols, "cell_px": cell_px},
        "_ref_bgr": ref_bgr,
        "_label_grid": label_grid,
    }


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------

_COLORS = [
    (0, 230, 0), (0, 160, 255), (255, 200, 0), (0, 100, 200), (200, 100, 255),
    (0, 220, 220), (150, 150, 255),
]


def visualize(ref_bgr: np.ndarray, label_grid: np.ndarray, cell_px: int, views: list[dict]) -> np.ndarray:
    h, w = ref_bgr.shape[:2]
    rows, cols = label_grid.shape

    # left: raw component-id grid, one flat color per component
    comp_ids = sorted(set(int(x) for x in label_grid.flatten()))
    id_to_color = {cid: _COLORS[i % len(_COLORS)] for i, cid in enumerate(comp_ids)}
    grid_vis = np.zeros((rows * cell_px, cols * cell_px, 3), dtype=np.uint8)
    for r in range(rows):
        for c in range(cols):
            color = id_to_color[int(label_grid[r, c])]
            grid_vis[r * cell_px:(r + 1) * cell_px, c * cell_px:(c + 1) * cell_px] = color
    grid_vis = cv2.resize(grid_vis, (w, h))
    grid_vis = cv2.addWeighted(grid_vis, 0.55, ref_bgr, 0.45, 0)

    # right: final filtered rectangles over the real frame
    boxed = ref_bgr.copy()
    for i, v in enumerate(views):
        x0, y0, x1, y1 = v["box"]
        color = _COLORS[i % len(_COLORS)]
        cv2.rectangle(boxed, (x0, y0), (x1, y1), color, 2)
        cv2.putText(boxed, f"{v['name']} {v['fraction']:.0%} fill={v.get('fill', '?')}",
                    (x0 + 6, y0 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)
    cv2.putText(boxed, f"views={len(views)}", (8, h - 8),
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)

    scale = 0.5
    grid_s = cv2.resize(grid_vis, (int(w * scale), int(h * scale)))
    boxed_s = cv2.resize(boxed, (int(w * scale), int(h * scale)))
    return np.hstack([grid_s, boxed_s])


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True)
    ap.add_argument("--n-frames", type=int, default=120)
    ap.add_argument("--start-frac", type=float, default=0.25)
    ap.add_argument("--end-frac", type=float, default=0.75)
    ap.add_argument("--cell-px", type=int, default=CELL_PX)
    ap.add_argument("--corr-threshold", type=float, default=CORR_THRESHOLD)
    ap.add_argument("--color-dissim-threshold", type=float, default=COLOR_DISSIM_THRESHOLD)
    ap.add_argument("--min-fraction", type=float, default=MIN_VIEW_FRACTION)
    ap.add_argument("--viz", action="store_true")
    ap.add_argument("--viz-out", metavar="PATH")
    ap.add_argument("--json", metavar="PATH", help="write result JSON here")
    args = ap.parse_args()

    result = split_views_motion_corr(
        args.video, n_frames=args.n_frames, start_frac=args.start_frac, end_frac=args.end_frac,
        cell_px=args.cell_px, corr_threshold=args.corr_threshold,
        color_dissim_threshold=args.color_dissim_threshold, min_fraction=args.min_fraction)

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
        vis = visualize(result["_ref_bgr"], result["_label_grid"], result["grid"]["cell_px"], views)
        out = args.viz_out or str(_OUT_DIR / (pathlib.Path(args.video).stem + "_motioncorr.jpg"))
        pathlib.Path(out).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(out, vis)
        print(f"[viz] -> {out}", file=sys.stderr)


if __name__ == "__main__":
    main()
