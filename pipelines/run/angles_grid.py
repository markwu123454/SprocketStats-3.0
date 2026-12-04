"""Camera angles of one match side by side, one column per angle on the broadcast's clock:
top row the cleaned tracks + OCR names (match_grid's bottom-left panel), bottom row the robots
on the field diagram through that angle's pose (match_grid's bottom-right panel).

Needs match_grid on the broadcast and match_angles on the other angles (tracks, poses, and
data/<match>_sync.json for the offsets). Writes data/<match>_<angle>-<angle>..._grid.mp4 with the
broadcast's audio.

Run from the repo root:
    .venv\\Scripts\\python -m pipelines.run.angles_grid 2026cmptx_sf2m1
    .venv\\Scripts\\python -m pipelines.run.angles_grid 2026cmptx_sf2m1 --angles broadcast,orbit,stands

Choices worth knowing:
  - Each frame of a non-broadcast angle is the one nearest broadcast time minus its sync offset,
    so the columns are only as aligned as the audio sync (~0.1 s, see match_angles).
  - The broadcast is placed through its largest view's single pose, as in match_grid. The orbit
    camera gets knocked between shots, so its robots go through the pose of the shot covering
    that frame (the nearest shot if none does).
  - Angles are normalised to 1920 px wide before drawing, so labels and dedupe distances
    (tuned on 1080p) look the same on the 4K orbit video.
"""

import argparse
import json
import sys
import tempfile
from collections import defaultdict, deque
from pathlib import Path

import cv2
import numpy as np

from pipelines.run.match_grid import BROADCAST_DATA, DATA, HOMOGRAPHY_DATA, clock_zero, ffmpeg, read_json

PW, PH = 960, 540
NORM_W = 1920
FONT = cv2.FONT_HERSHEY_SIMPLEX
SOURCES = {"broadcast": "FIRST broadcast", "orbit": "FRC 1690 driver-station camera",
           "stands": "FRC 1676 stands camera"}


def stem(key, angle):
    return key if angle == "broadcast" else f"{key}_{angle}"


def banner(img, lines, bottom=False):
    h = 8 + 22 * len(lines)
    top = img.shape[0] - h if bottom else 0
    over = img.copy()
    cv2.rectangle(over, (0, top), (img.shape[1], top + h), (0, 0, 0), -1)
    cv2.addWeighted(over, 0.65, img, 0.35, 0, img)
    for k, s in enumerate(lines):
        cv2.putText(img, s, (8, top + 20 + 22 * k), FONT, 0.55, (255, 255, 255), 1, cv2.LINE_AA)


def cameras(s):
    """The largest view's solved shots: (box, [(frame_range or None, K, dist, R, t)])."""
    views = read_json(BROADCAST_DATA / f"{s}_views.json")["views"]
    poses = read_json(HOMOGRAPHY_DATA / "detections" / f"{s}_poses.json") or {}
    intr = read_json(HOMOGRAPHY_DATA / "calibration" / f"{s}_intrinsics.json") or {}
    view = max(views, key=lambda v: v["fraction"])
    if view["name"] not in poses:
        return view["box"], []
    p = poses[view["name"]]
    shots = []
    for e in [p, *p.get("other_segments", [])]:
        seg = e.get("segment") or {}
        k = intr.get(seg.get("label")) or intr.get(view["name"])
        if k is None:
            continue
        R, _ = cv2.Rodrigues(np.array(e["rvec"], float))
        rng = seg.get("frame_range") if seg.get("n_segments", 1) > 1 else None
        shots.append((rng, np.array(k["K"], float), np.array(k["dist"], float), R, np.array(e["tvec_m"], float)))
    return view["box"], shots


def shot_at(shots, src_frame):
    if len(shots) <= 1 or src_frame is None:
        return shots[0] if shots else None
    return min(shots, key=lambda s: 0 if s[0][0] <= src_frame <= s[0][1]
               else min(abs(src_frame - s[0][0]), abs(src_frame - s[0][1])))


def to_field(x, y, box, cam):
    """Frame pixel on the carpet -> field (x, y) m: the pixel's ray meets the z=0 plane."""
    x0, y0, x1, y1 = box
    _, K, d, R, t = cam
    if not (x0 <= x < x1 and y0 <= y < y1):
        return None
    n = cv2.undistortPoints(np.array([[[x - x0, y - y0]]], float), K, d).reshape(2)
    c, ray = -R.T @ t, R.T @ np.array([n[0], n[1], 1.0])
    if abs(ray[2]) < 1e-9 or -c[2] / ray[2] <= 0:
        return None
    p = c + (-c[2] / ray[2]) * ray
    return float(p[0]), float(p[1])


class Angle:
    """One angle's video, tracks and camera, stepped to a requested video time."""

    def __init__(self, key, angle, offset):
        from better_sampling.match_data import sample_frames
        from broadcast.run.layouts import layout_for
        from mtmct.run import track_robots
        from mtmct.run.tracker import FPS, frames_index
        self.angle, self.offset, s = angle, offset, stem(key, angle)
        saved = read_json(track_robots.OUT_DIR / f"{s}.json")
        if saved is None:
            sys.exit(f"{s}: no tracks; run match_grid / match_angles first")
        tracks = track_robots.tracks_from_saved(saved)
        noise = set(saved["noise"])
        self.shown = {tid: t for tid, t in tracks.items() if tid not in noise}
        self.labels = {int(tid): tuple(lab) for tid, lab in saved["labels"].items()}
        self.alliance_of = {t: side for side, ts in saved["teams"].items() for t in ts}
        self.per_frame = frames_index(self.shown)
        self.read_at = {(r["frame"], r["track"]): r for r in saved["reads"]}
        self.layout = layout_for(s)
        self.box, self.shots = cameras(s)
        video = DATA / f"{s}.mp4"
        cap = cv2.VideoCapture(str(video))
        self.src_fps = cap.get(cv2.CAP_PROP_FPS)
        cap.release()
        self.frames = enumerate(sample_frames(video, FPS))  # the sampling track indices count
        self.cur, self.nxt = None, next(self.frames, None)
        self.trails = defaultdict(lambda: deque(maxlen=20))

    def at(self, t):
        """(sample index, video time, frame) nearest video time t, or None outside the video."""
        while self.nxt is not None and self.nxt[1][0] <= t + 0.05:
            self.cur, self.nxt = self.nxt, next(self.frames, None)
        if self.cur is None or (self.nxt is None and t - self.cur[1][0] > 0.2):
            return None
        i, (tv, frame) = self.cur
        return i, tv, frame


def field_canvas():
    """match_grid's field panel background: the diagram rotated 180 deg (red on the right)."""
    from pipelines.run import field_diagram
    top_margin = 52
    DW = PW - 16
    DH = round(DW * field_diagram.H0 / field_diagram.W0)
    DX0, DY0 = 8, top_margin + (PH - top_margin - DH) // 2
    img = np.full((PH, PW, 3), 245, np.uint8)
    img[DY0:DY0 + DH, DX0:DX0 + DW] = cv2.rotate(field_diagram.render(DW, DH), cv2.ROTATE_180)
    cv2.rectangle(img, (DX0 - 1, DY0 - 1), (DX0 + DW, DY0 + DH), (120, 120, 120), 1)

    def fpx(x, y):
        u, v = field_diagram.field_to_diagram(x, y, DW, DH)
        return int(round(DX0 + DW - u)), int(round(DY0 + DH - v))
    return img, fpx


def panels(a: Angle, got, canvas, fpx):
    """(tracks panel, field panel) for one angle at one output frame."""
    from mtmct.debug.render_tracks import ALLIANCE_BGR, draw_tag
    from mtmct.run.tracker import DUP_DIST
    name = f"{a.angle} ({SOURCES.get(a.angle, a.angle)})"
    if got is None:
        blank = np.zeros((PH, PW, 3), np.uint8)
        banner(blank, [f"{name}: no frame at this time"])
        return blank, canvas.copy()
    i, tv, frame = got
    H, W = frame.shape[:2]
    s = NORM_W / W
    img = cv2.resize(frame, (NORM_W, round(H * s)), interpolation=cv2.INTER_AREA)
    no_go = a.layout.overlay_px(*img.shape[1::-1])
    cam = shot_at(a.shots, round(tv * a.src_fps))
    drawn, placed, robots = [], [], []
    for tid, x, y in sorted((e for e in a.per_frame.get(i, []) if e[0] in a.shown),
                            key=lambda e: -len(a.shown[e[0]].points)):
        team, how, _ = a.labels.get(tid, (None, None, None))
        if any(np.hypot(x - dx, y - dy) < DUP_DIST / s and (team is None or dt == team)
               for dt, dx, dy in drawn):
            continue  # one tag per robot even when two tracks sit on it
        drawn.append((team, x, y))
        r = a.read_at.get((i, tid))
        if r is not None:
            cv2.polylines(img, [(np.asarray(r["quad"]) * s).astype(np.int32)], True, (0, 255, 255), 3)
        col = ALLIANCE_BGR[a.alliance_of[team]] if team else (150, 150, 150)
        draw_tag(img, int(x * s), int(y * s), (team + ("*" if how != "read" else "")) if team else "?",
                 col, r is not None, no_go, placed)
        p = to_field(x, y, a.box, cam) if cam else None
        if p is not None:
            robots.append((team, p, how))
    top = cv2.resize(img, (PW, PH), interpolation=cv2.INTER_AREA)
    shift = f"   (t_broadcast {a.offset:+.3f} s)" if a.angle != "broadcast" else ""
    banner(top, [f"{name}   video t={tv:6.1f}s{shift}",
                 f"cleaned tracks + OCR names: {len(drawn)} robots   * = by inference   ? = unnamed"])

    here = {team for team, _, _ in robots if team}
    for team, p, _ in robots:
        if team:
            a.trails[team].append(p)
    for team in list(a.trails):
        if team not in here and a.trails[team]:
            a.trails[team].popleft()
    field = canvas.copy()
    for team, pts in a.trails.items():
        q = [fpx(*p) for p in pts]
        for u, v in zip(q, q[1:]):
            cv2.line(field, u, v, ALLIANCE_BGR[a.alliance_of[team]], 3, cv2.LINE_AA)
    for team, (fx, fy), how in robots:
        c = fpx(fx, fy)
        cv2.circle(field, c, 11, ALLIANCE_BGR[a.alliance_of[team]] if team else (130, 130, 130), -1, cv2.LINE_AA)
        cv2.circle(field, c, 11, (0, 0, 0), 2, cv2.LINE_AA)
        txt = (team + ("*" if how != "read" else "")) if team else "?"
        (tw, _), _ = cv2.getTextSize(txt, FONT, 0.65, 2)
        org = (c[0] - tw // 2, c[1] - 17)
        cv2.putText(field, txt, org, FONT, 0.65, (255, 255, 255), 5, cv2.LINE_AA)
        cv2.putText(field, txt, org, FONT, 0.65, (0, 0, 0), 2, cv2.LINE_AA)
    how_placed = ("no solved pose: nothing placed" if not a.shots else
                  f"robot dots through the {a.angle} pose" + (f" (shot of frames {cam[0][0]}-{cam[0][1]})"
                                                              if cam and cam[0] else ""))
    banner(field, [f"{a.angle}: {how_placed}; trails = last 2 s",
                   f"on field now: {', '.join(sorted(r[0] for r in robots if r[0])) or '-'}"])
    return top, field


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("match_key")
    ap.add_argument("--angles", default="broadcast,orbit", help="columns, left to right (default: %(default)s)")
    args = ap.parse_args()
    key, names = args.match_key, args.angles.split(",")
    sync = read_json(DATA / f"{key}_sync.json") or {"angles": {}}
    offsets = {n: 0.0 if n == "broadcast" else sync["angles"].get(n, {}).get("offset_s") for n in names}
    if missing := [n for n, o in offsets.items() if o is None]:
        sys.exit(f"{key}: no sync offset for {missing}; run match_angles first")
    angles = [Angle(key, n, offsets[n]) for n in names]
    match = read_json(BROADCAST_DATA / f"{key}_match.json")
    zero = clock_zero(match)
    t_start = max(0.0, match["window"].get("start_sec", 0.0) - 2.0)
    t_end = (zero if zero is not None else match["window"].get("end_sec", 1e9)) + 2.0
    canvas, fpx = field_canvas()
    out = DATA / f"{key}_{'-'.join(names)}_grid.mp4"
    with tempfile.TemporaryDirectory() as td:
        silent = Path(td) / "silent.mp4"
        writer = cv2.VideoWriter(str(silent), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (PW * len(angles), 2 * PH))
        n = 0
        for t in np.arange(t_start, t_end, 0.1):
            cols = [np.vstack(panels(a, a.at(t - a.offset), canvas, fpx)) for a in angles]
            grid = np.hstack(cols)
            for k in range(1, len(angles)):
                cv2.line(grid, (k * PW, 0), (k * PW, 2 * PH), (255, 255, 255), 2)
            cv2.line(grid, (0, PH), (PW * len(angles), PH), (255, 255, 255), 2)
            writer.write(grid)
            n += 1
            if n % 300 == 0:
                print(f"  {t:.0f}s", flush=True)
        writer.release()
        ffmpeg("-i", silent, "-ss", f"{t_start:.4f}", "-i", DATA / f"{key}.mp4", "-map", "0:v:0", "-map", "1:a:0",
               "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p",
               "-c:a", "aac", "-b:a", "128k", "-shortest", "-movflags", "+faststart", out)
    print(f"{t_start:.1f}-{t_end:.1f}s of the broadcast -> {out}", flush=True)


if __name__ == "__main__":
    main()
