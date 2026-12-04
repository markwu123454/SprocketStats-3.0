#!/usr/bin/env python3
"""
Step 3 — Post-hoc re-identification: stitch ByteTrack segments broken by
field-element occlusion into continuous robot histories.

Algorithm:
  1. Load _detections.jsonl → per-track metadata (start/end time & position)
  2. Build a 2D detection density heatmap over the field; low-density cells
     are dead zones where field elements block the camera.
  3. For each same-alliance pair (A ends before B starts), apply:
       a. Time gap in [min_gap, max_gap]
       b. Straight-line distance ≤ max_speed × gap  (physically plausible)
       c. The A→B path passes through or near a dead zone  (if the path
          crossed visible field we would have seen the robot in between)
  4. Greedy assignment: accept merges in gap-time order; each track's
     start-end may only be merged once.
  5. Union-find to chain A→B→C into one robot group.
  6. Output _reid.json with grouped robot segments.

Dead zones emerge directly from the detections — no field map needed.
They correspond to areas where no robot is ever detected (field structures,
scoring zones, etc. that block the camera view).

Usage:
  python 03_reid.py
  python 03_reid.py --match match2
  python 03_reid.py --match match2 --max-gap 12 --max-speed 5 --min-det 8
"""
import argparse, json, pathlib
import numpy as np
from scipy.ndimage import binary_dilation, gaussian_filter

ROOT = pathlib.Path(__file__).parent.parent   # tracking/

# ── defaults ──────────────────────────────────────────────────────────────────
MIN_GAP_S        = 0.2    # ignore pairs closer than this (likely same track split)
MAX_GAP_S        = 15.0   # ignore pairs farther apart (probably different robots)
MAX_SPEED_MPS    = 5.0    # FRC robot speed cap for plausibility check
MIN_TRACK_DET    = 5      # skip tracks shorter than this
GRID_RES_M       = 0.3    # 30 cm cells for the density grid

# Real field footprint (homography/pipeline/03_solve_pose.py's convention:
# x in [0, FIELD_LENGTH_M], y in [0, FIELD_WIDTH_M], camera sits outside at
# negative/large y). The dead-zone grid MUST be bounded to this -- earlier
# version built its bounds from the raw min/max of detection positions, and
# a handful of outlier back-projections (a YOLO/HRNet hit near the crop's
# top edge, close to the horizon, back-projects to a field point far outside
# the real field) stretched the grid well past the field boundary, so "low
# density" ended up flagging the stands as a dead zone instead of an actual
# field structure. Confirmed visually via tracking/viz/02_export_overlay.py
# (2026-08-19) -- the shaded regions sat outside the field entirely.
FIELD_LENGTH_M   = 16.541
FIELD_WIDTH_M    = 8.211
DEAD_THRESH_FRAC = 0.03   # cells below 3% of peak density = dead zone
DEAD_DILATE      = 2      # dilate dead zone by this many cells (be generous)
N_PATH_SAMPLES   = 24     # sample points along A→B for dead-zone check


# ── union-find ────────────────────────────────────────────────────────────────

class UnionFind:
    def __init__(self):
        self._p = {}

    def find(self, x):
        self._p.setdefault(x, x)
        if self._p[x] != x:
            self._p[x] = self.find(self._p[x])
        return self._p[x]

    def union(self, x, y):
        self._p[self.find(x)] = self.find(y)


# ── helpers ───────────────────────────────────────────────────────────────────

def load_records(path):
    records = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            s = line.strip().replace("\x00", "")
            if not s:
                continue
            try:
                records.append(json.loads(s))
            except json.JSONDecodeError:
                pass
    return records


def build_track_meta(records, min_det):
    """
    Aggregate per-track metadata from detection records.
    Returns {track_id: {...}} filtered to tracks with >= min_det detections.
    Alliance is majority-vote in case YOLO flips class across frames.
    """
    tracks = {}
    for rec in records:
        t = rec["t"]
        for alliance in ("blue", "red"):
            for d in rec[alliance]:
                tid = d.get("track_id")
                if tid is None:
                    continue
                if tid not in tracks:
                    tracks[tid] = {
                        "id":       tid,
                        "votes":    {},
                        "t_start":  t,
                        "x_start":  d["x"],
                        "y_start":  d["y"],
                        "dets":     [],
                    }
                tr = tracks[tid]
                tr["votes"][alliance] = tr["votes"].get(alliance, 0) + 1
                tr["t_end"]  = t
                tr["x_end"]  = d["x"]
                tr["y_end"]  = d["y"]
                tr["dets"].append((t, d["x"], d["y"]))

    result = {}
    for tid, tr in tracks.items():
        if len(tr["dets"]) < min_det:
            continue
        tr["alliance"] = max(tr["votes"], key=tr["votes"].get)
        del tr["votes"]
        result[tid] = tr
    return result


def build_dead_zone(records, grid_res, thresh_frac, dilate):
    """
    Build a boolean dead-zone mask from all detection positions, bounded to
    the real field footprint (FIELD_LENGTH_M x FIELD_WIDTH_M) -- see the
    module-level comment on those constants for why this bound is required.
    Returns (dead_mask, x_min, y_min, grid_res) or (None, ...) if no data.
    """
    xs = np.array([d["x"] for rec in records for a in ("blue","red") for d in rec[a]])
    ys = np.array([d["y"] for rec in records for a in ("blue","red") for d in rec[a]])
    if len(xs) == 0:
        return None, 0.0, 0.0, grid_res

    # Drop detections whose back-projected field position falls outside the
    # real field -- these are bad ray geometry (near-horizon pixel -> a
    # nearly-parallel ray -> a far-away z=0 intersection), not real robot
    # positions, and must not be allowed to stretch the grid or count toward
    # any cell's density.
    on_field = (xs >= 0) & (xs <= FIELD_LENGTH_M) & (ys >= 0) & (ys <= FIELD_WIDTH_M)
    xs, ys = xs[on_field], ys[on_field]
    if len(xs) == 0:
        return None, 0.0, 0.0, grid_res

    x_min, y_min = 0.0, 0.0
    nx = max(2, int(FIELD_LENGTH_M / grid_res) + 1)
    ny = max(2, int(FIELD_WIDTH_M  / grid_res) + 1)

    H = np.zeros((nx, ny), dtype=np.float64)
    xi = np.clip((xs / grid_res).astype(int), 0, nx - 1)
    yi = np.clip((ys / grid_res).astype(int), 0, ny - 1)
    np.add.at(H, (xi, yi), 1)

    H_sm  = gaussian_filter(H, sigma=2.0)
    dead  = H_sm < (H_sm.max() * thresh_frac)

    # Mask out the border cells — they're low-density because the field edge
    # is at the crop boundary, not because of a field element.
    dead[:2, :]  = False
    dead[-2:, :] = False
    dead[:, :2]  = False
    dead[:, -2:] = False

    if dilate > 0:
        struct = np.ones((3, 3), dtype=bool)
        dead   = binary_dilation(dead, structure=struct, iterations=dilate)

    return dead, x_min, y_min, grid_res


def path_hits_dead_zone(x1, y1, x2, y2, dead, x_min, y_min, grid_res, n=N_PATH_SAMPLES):
    """True if any sample along the straight-line A→B path falls in a dead zone."""
    if dead is None:
        return False
    nx, ny = dead.shape
    xs = np.linspace(x1, x2, n)
    ys = np.linspace(y1, y2, n)
    xi = np.clip(((xs - x_min) / grid_res).astype(int), 0, nx - 1)
    yi = np.clip(((ys - y_min) / grid_res).astype(int), 0, ny - 1)
    return bool(dead[xi, yi].any())


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--match",       default="match2")
    ap.add_argument("--in",          dest="in_path",  default=None)
    ap.add_argument("--out",         dest="out_path", default=None)
    ap.add_argument("--min-gap",     type=float, default=MIN_GAP_S)
    ap.add_argument("--max-gap",     type=float, default=MAX_GAP_S)
    ap.add_argument("--max-speed",   type=float, default=MAX_SPEED_MPS)
    ap.add_argument("--min-det",     type=int,   default=MIN_TRACK_DET)
    ap.add_argument("--grid-res",    type=float, default=GRID_RES_M)
    ap.add_argument("--dead-thresh", type=float, default=DEAD_THRESH_FRAC)
    ap.add_argument("--dead-dilate", type=int,   default=DEAD_DILATE)
    args = ap.parse_args()

    data_dir = ROOT / "data"
    in_path  = pathlib.Path(args.in_path)  if args.in_path  \
               else data_dir / f"{args.match}_detections.jsonl"
    out_path = pathlib.Path(args.out_path) if args.out_path \
               else data_dir / f"{args.match}_reid.json"

    records = load_records(in_path)
    if not records:
        print("[error] empty detections file"); return
    print(f"[input]  {len(records)} frames  {in_path.name}")
    print(f"         t={records[0]['t']:.1f}s – {records[-1]['t']:.1f}s")

    tracks = build_track_meta(records, args.min_det)
    track_list = sorted(tracks.values(), key=lambda t: t["t_start"])
    n_input = len(track_list)
    print(f"[tracks] {n_input} qualifying tracks (≥{args.min_det} det each)")

    dead, x_min, y_min, grid_res = build_dead_zone(
        records, args.grid_res, args.dead_thresh, args.dead_dilate)
    n_dead = int(dead.sum()) if dead is not None else 0
    area   = n_dead * args.grid_res ** 2
    print(f"[field]  dead zone: {n_dead} cells  ≈ {area:.1f} m²  "
          f"(thresh={args.dead_thresh:.0%} of peak density)")

    # ── find candidate merges ──────────────────────────────────────────────────
    by_alliance: dict[str, list] = {}
    for tr in track_list:
        by_alliance.setdefault(tr["alliance"], []).append(tr)

    candidates = []   # (a_id, b_id, gap_s)
    for a_tracks in by_alliance.values():
        n = len(a_tracks)
        for i in range(n):
            a = a_tracks[i]
            for j in range(i + 1, n):
                b = a_tracks[j]
                if a["t_end"] >= b["t_start"]:
                    continue
                gap = b["t_start"] - a["t_end"]
                if gap < args.min_gap or gap > args.max_gap:
                    continue
                dist = np.hypot(b["x_start"] - a["x_end"],
                                b["y_start"] - a["y_end"])
                if dist > args.max_speed * gap:
                    continue
                if not path_hits_dead_zone(a["x_end"], a["y_end"],
                                           b["x_start"], b["y_start"],
                                           dead, x_min, y_min, grid_res):
                    continue
                candidates.append((a["id"], b["id"], gap))

    candidates.sort(key=lambda c: c[2])   # shortest gap first
    print(f"[merge]  {len(candidates)} candidate pairs after all filters")

    # ── greedy assignment ──────────────────────────────────────────────────────
    # Each track's right-end (A.end) and left-end (B.start) may only merge once.
    merged_right: set[int] = set()
    merged_left:  set[int] = set()
    merges = []
    for a_id, b_id, gap in candidates:
        if a_id in merged_right or b_id in merged_left:
            continue
        merged_right.add(a_id)
        merged_left.add(b_id)
        merges.append((a_id, b_id, gap))

    print(f"         → {len(merges)} merges accepted")

    # ── union-find → robot groups ──────────────────────────────────────────────
    uf = UnionFind()
    for tid in tracks:
        uf.find(tid)
    for a_id, b_id, _ in merges:
        uf.union(a_id, b_id)

    groups: dict[int, list] = {}
    for tid, tr in tracks.items():
        groups.setdefault(uf.find(tid), []).append(tr)

    for g in groups.values():
        g.sort(key=lambda t: t["t_start"])

    # Sort robots by alliance then earliest appearance
    group_list = sorted(groups.values(),
                        key=lambda g: (g[0]["alliance"], g[0]["t_start"]))

    robots = []
    for robot_id, g in enumerate(group_list):
        n_det = sum(len(t["dets"]) for t in g)
        robots.append({
            "robot_id":     robot_id,
            "alliance":     g[0]["alliance"],
            "track_ids":    [t["id"] for t in g],
            "t_start":      g[0]["t_start"],
            "t_end":        g[-1]["t_end"],
            "n_detections": n_det,
            "segments": [
                {"track_id": t["id"],
                 "t_start":  t["t_start"],
                 "t_end":    t["t_end"],
                 "n_det":    len(t["dets"])}
                for t in g
            ],
        })

    output = {
        "match":           args.match,
        "n_input_tracks":  n_input,
        "n_robots":        len(robots),
        "merges_accepted": len(merges),
        "dead_zone_cells": n_dead,
        "dead_zone_m2":    round(area, 2),
        "robots":          robots,
    }

    out_path.write_text(json.dumps(output, indent=2))
    print(f"\n[done]  {len(robots)} robot groups  →  {out_path.name}")

    # ── summary table ──────────────────────────────────────────────────────────
    print()
    print("─" * 72)
    for alliance in ("blue", "red"):
        arob = [r for r in robots if r["alliance"] == alliance]
        singles = sum(1 for r in arob if len(r["track_ids"]) == 1)
        merged  = len(arob) - singles
        print(f"\n  {alliance.upper()}  "
              f"({len(arob)} groups: {singles} single-track, {merged} merged)")
        for r in arob:
            if len(r["segments"]) == 1:
                s = r["segments"][0]
                print(f"    robot_{r['robot_id']:02d}  "
                      f"tr{s['track_id']:>4}  "
                      f"{s['t_start']:>5.1f}s – {s['t_end']:>5.1f}s  "
                      f"({s['n_det']} det)")
            else:
                segs = " → ".join(
                    f"tr{s['track_id']}({s['t_start']:.1f}–{s['t_end']:.1f}s)"
                    for s in r["segments"])
                print(f"    robot_{r['robot_id']:02d}  {segs}  "
                      f"[{r['n_detections']} det total]")
    print("─" * 72)


if __name__ == "__main__":
    main()
