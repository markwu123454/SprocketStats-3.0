#!/usr/bin/env python3
"""
Step 2 — Assign stable track IDs across frames using Hungarian matching.

Per-alliance Hungarian matching on field Euclidean distance, with EMA
position smoothing and first-order velocity to coast through occlusions.

Key robustness features:
  • Detection dedup  — merge same-alliance detections within min_det_dist
                       before matching, preventing two-peaks-one-robot confusion
  • Velocity cap     — if an update implies speed > max_speed, accept the
                       position match but don't corrupt the velocity estimate
  • Coast decay      — velocity decays each coast step so a track slows to a
                       stop instead of flying off-screen when HRNet goes wild

Input:  tracking/data/<match>_detections.jsonl
Output: tracking/data/<match>_tracks.jsonl
  {"frame": N, "t": sec, "tracks": [
      {"track_id": K, "alliance": "blue"|"red", "x": m, "y": m, "conf": f}, ...
  ]}

Usage:
  python 02_track.py
  python 02_track.py --match match2
  python 02_track.py --match match2 --max-dist 1.5 --death 60 --min-det-dist 0.6
"""
import argparse, json, pathlib
import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = pathlib.Path(__file__).parent.parent   # tracking/

# ── defaults (all overridable via CLI) ────────────────────────────────────────
MAX_MATCH_DIST_M  = 1.5    # max field dist (m) to assign a detection to a track
EMA_ALPHA         = 0.5    # position/velocity EMA weight (higher = trust obs more)
DEATH_FRAMES      = 60     # video frames without a match → retire track
MIN_TRACK_FRAMES  = 8      # min matched frames to appear in output / summary
MIN_DET_DIST_M    = 0.5    # merge same-alliance detections closer than this (m)
MAX_SPEED_MPS     = 5.0    # FRC robot speed cap (m/s); above this = bad detection
COAST_DECAY       = 0.80   # multiply velocity by this each coast step (0–1)
# dt per detection step is computed from the first two frames at runtime


class Track:
    _next_id = 0

    def __init__(self, alliance, x, y, frame, t_sec, conf):
        self.id       = Track._next_id;  Track._next_id += 1
        self.alliance = alliance
        self.x  = x;  self.y  = y
        self.vx = 0.0; self.vy = 0.0
        self.born_frame = frame
        self.born_t     = t_sec
        self.last_frame = frame
        self.last_t     = t_sec
        self.n_matched  = 1
        self.history = [{"frame": frame, "t": t_sec,
                         "x": round(x, 4), "y": round(y, 4),
                         "conf": round(conf, 4)}]

    def predict(self):
        return self.x + self.vx, self.y + self.vy

    def update(self, x, y, frame, t_sec, conf, max_speed_per_step):
        dx, dy = x - self.x, y - self.y
        speed  = np.hypot(dx, dy)

        # Update position regardless — the robot IS somewhere near here
        self.x = EMA_ALPHA * x + (1 - EMA_ALPHA) * self.x
        self.y = EMA_ALPHA * y + (1 - EMA_ALPHA) * self.y

        # Only update velocity if the implied motion is physically plausible.
        # An implausibly large jump means HRNet fired a noisy peak; updating
        # velocity with it would send the coast in the wrong direction.
        if speed <= max_speed_per_step:
            self.vx = EMA_ALPHA * dx + (1 - EMA_ALPHA) * self.vx
            self.vy = EMA_ALPHA * dy + (1 - EMA_ALPHA) * self.vy
        # else: keep previous velocity — effectively "ignore this jump"

        self.last_frame = frame
        self.last_t     = t_sec
        self.n_matched += 1
        self.history.append({"frame": frame, "t": t_sec,
                              "x": round(x, 4), "y": round(y, 4),
                              "conf": round(conf, 4)})

    def coast(self):
        """Advance by current velocity, then decay so we slow to a stop."""
        self.x += self.vx
        self.y += self.vy
        self.vx *= COAST_DECAY
        self.vy *= COAST_DECAY


def dedup_dets(dets, min_dist):
    """
    Remove same-alliance detections that are closer than min_dist to a
    higher-confidence detection.  Prevents two heatmap peaks on the same
    robot from spawning two separate tracks.
    Input/output: list of (x, y, conf) sorted highest conf first.
    """
    if len(dets) <= 1:
        return dets
    # Sort highest confidence first so we keep the best peak
    sorted_d = sorted(dets, key=lambda d: -d[2])
    kept = [sorted_d[0]]
    for dx, dy, dc in sorted_d[1:]:
        if all(np.hypot(dx - kx, dy - ky) >= min_dist for kx, ky, _ in kept):
            kept.append((dx, dy, dc))
    return kept


def hungarian_match(tracks, dets, max_dist):
    """
    Match active tracks to detections by minimum predicted-field distance.
    Returns: (matched [(ti, di)], unmatched_track_indices, unmatched_det_indices)
    """
    if not tracks or not dets:
        return [], list(range(len(tracks))), list(range(len(dets)))

    cost = np.full((len(tracks), len(dets)), np.inf)
    for ti, tr in enumerate(tracks):
        px, py = tr.predict()
        for di, (dx, dy, _) in enumerate(dets):
            cost[ti, di] = np.hypot(px - dx, py - dy)

    row, col = linear_sum_assignment(cost)
    matched     = []
    unmatched_t = set(range(len(tracks)))
    unmatched_d = set(range(len(dets)))
    for r, c in zip(row, col):
        if cost[r, c] <= max_dist:
            matched.append((r, c))
            unmatched_t.discard(r)
            unmatched_d.discard(c)

    return matched, list(unmatched_t), list(unmatched_d)


def main():
    global EMA_ALPHA, COAST_DECAY
    ap = argparse.ArgumentParser()
    ap.add_argument("--match",        default="match2")
    ap.add_argument("--in",           dest="in_path",  default=None)
    ap.add_argument("--out",          dest="out_path", default=None)
    ap.add_argument("--max-dist",     type=float, default=MAX_MATCH_DIST_M,
                    help="max match distance (m) to assign detection to track")
    ap.add_argument("--death",        type=int,   default=DEATH_FRAMES,
                    help="video frames without match before track retires")
    ap.add_argument("--min-frames",   type=int,   default=MIN_TRACK_FRAMES,
                    help="minimum matched frames to include in output / summary")
    ap.add_argument("--alpha",        type=float, default=EMA_ALPHA,
                    help="EMA alpha (position + velocity)")
    ap.add_argument("--min-det-dist", type=float, default=MIN_DET_DIST_M,
                    help="merge same-alliance detections closer than this (m)")
    ap.add_argument("--max-speed",    type=float, default=MAX_SPEED_MPS,
                    help="robot speed cap (m/s); faster jumps skip velocity update")
    ap.add_argument("--coast-decay",  type=float, default=COAST_DECAY,
                    help="velocity decay per coast step (0=instant stop, 1=no decay)")
    args = ap.parse_args()

    EMA_ALPHA   = args.alpha
    COAST_DECAY = args.coast_decay

    data_dir = ROOT / "data"
    in_path  = pathlib.Path(args.in_path)  if args.in_path  \
               else data_dir / f"{args.match}_detections.jsonl"
    out_path = pathlib.Path(args.out_path) if args.out_path \
               else data_dir / f"{args.match}_tracks.jsonl"

    print(f"[config] match={args.match}  max_dist={args.max_dist}m  "
          f"death={args.death}fr  min_frames={args.min_frames}")
    print(f"         alpha={EMA_ALPHA}  min_det_dist={args.min_det_dist}m  "
          f"max_speed={args.max_speed}m/s  coast_decay={COAST_DECAY}")

    records = []
    with open(in_path, encoding="utf-8") as fh:
        for lineno, raw in enumerate(fh, 1):
            s = raw.strip().replace("\x00", "")
            if not s:
                continue
            try:
                records.append(json.loads(s))
            except json.JSONDecodeError as e:
                print(f"[warn] skipping bad line {lineno}: {e} — {repr(s[:60])}")

    if not records:
        print("[error] empty detections file"); return
    print(f"[input] {len(records)} frames  "
          f"t={records[0]['t']:.1f}s – {records[-1]['t']:.1f}s")

    # Detection-frame time step → max metres per detection step
    if len(records) > 1:
        dt = records[1]["t"] - records[0]["t"]
    else:
        dt = 3 / 30.0   # fallback
    max_speed_per_step = args.max_speed * dt
    print(f"[dt]    {dt*1000:.1f}ms/step  max_step_dist={max_speed_per_step:.3f}m")

    active  = {"blue": [], "red": []}
    retired = {"blue": [], "red": []}
    frame_out: dict = {}

    for rec in records:
        frame = rec["frame"]
        t_sec = rec["t"]
        frame_out[frame] = []

        for alliance in ("blue", "red"):
            raw_dets = [(d["x"], d["y"], d["conf"]) for d in rec[alliance]]
            dets     = dedup_dets(raw_dets, args.min_det_dist)
            trks     = active[alliance]

            matched, unmatched_t, unmatched_d = hungarian_match(
                trks, dets, args.max_dist)

            for ti, di in matched:
                dx, dy, dconf = dets[di]
                trks[ti].update(dx, dy, frame, t_sec, dconf, max_speed_per_step)

            for ti in unmatched_t:
                trks[ti].coast()

            for di in unmatched_d:
                dx, dy, dconf = dets[di]
                trks.append(Track(alliance, dx, dy, frame, t_sec, dconf))

            # Retire dead tracks
            surviving = []
            for tr in trks:
                if frame - tr.last_frame > args.death:
                    retired[alliance].append(tr)
                else:
                    surviving.append(tr)
            active[alliance] = surviving

        # Emit smoothed positions for all active tracks this frame
        for alliance in ("blue", "red"):
            for tr in active[alliance]:
                frame_out[frame].append({
                    "track_id": tr.id,
                    "alliance": alliance,
                    "x": round(tr.x, 4),
                    "y": round(tr.y, 4),
                    "conf": round(tr.history[-1]["conf"] if tr.history else 0.0, 4),
                })

    for alliance in ("blue", "red"):
        retired[alliance].extend(active[alliance])

    with open(out_path, "w") as fout:
        for rec in records:
            fout.write(json.dumps({
                "frame":  rec["frame"],
                "t":      rec["t"],
                "tracks": frame_out.get(rec["frame"], []),
            }) + "\n")

    print(f"[done] -> {out_path.name}")

    # ── Summary ───────────────────────────────────────────────────────────────
    all_qual = {a: [t for t in retired[a] if t.n_matched >= args.min_frames]
                for a in ("blue", "red")}
    all_born = {a: len(retired[a]) for a in ("blue", "red")}

    print()
    print("─" * 68)
    print(f"{'TRACK SUMMARY':^68}")
    print("─" * 68)
    for alliance in ("blue", "red"):
        qual  = sorted(all_qual[alliance], key=lambda t: -t.n_matched)
        total = all_born[alliance]
        print(f"\n  {alliance.upper()}  "
              f"({len(qual)} tracks ≥ {args.min_frames} frames  |  {total} total born)")
        if not qual:
            print("    (none)"); continue
        print(f"  {'id':>4}  {'born':>7}  {'end':>7}  {'matched':>8}  "
              f"{'dur(s)':>7}  {'final x':>8}  {'final y':>8}")
        for tr in qual:
            dur_s = tr.last_t - tr.born_t
            print(f"  {tr.id:>4}  {tr.born_t:>6.1f}s  {tr.last_t:>6.1f}s  "
                  f"{tr.n_matched:>8}  {dur_s:>6.1f}s  "
                  f"{tr.x:>8.2f}  {tr.y:>8.2f}")

    n_qual = sum(len(v) for v in all_qual.values())
    n_born = sum(all_born.values())
    print()
    print(f"  Total: {n_qual} qualifying tracks  "
          f"({n_born} born, {n_born - n_qual} too short)")
    print("─" * 68)


if __name__ == "__main__":
    main()
