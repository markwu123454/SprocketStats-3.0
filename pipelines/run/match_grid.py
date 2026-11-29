"""One match, from TBA's video to a 2x2 grid video, chaining every module's run/ steps.

  video       TBA's YouTube link -> data/<match>.mp4 (video + audio), hard-linked to <repo>/<match>.mp4
  phases      broadcast detect_phases (audio cues)
  overlay     broadcast detect_overlay -> read_overlay -> identify_fields
  homography  broadcast split_views -> homography detect_tags -> solve_pose, sampling only the
              overlay clock's run of the original video (see clock_fractions)
  tracks      mtmct track_robots with the YOLO26-L pose spotter in place of HRNet; every raw
              detection is also saved to data/<match>_yolo_raw.json
  grid        data/<match>_grid.mp4, match window only, with audio:
                top left  broadcast + homography: camera views, overlay fields read, field projected
                top right raw YOLO pose detections
                bottom left  cleaned tracks + OCR names
                bottom right robots on the field diagram, through the largest view's pose
A step is skipped when its output exists; --redo runs it again, and every step that uses its
output runs again with it.

Run from the repo root (TBA_API_KEY in .env or the environment):
    .venv\\Scripts\\python -m pipelines.run.match_grid 2026cascmp_sf5m1
    .venv\\Scripts\\python -m pipelines.run.match_grid 2026cascmp_sf5m1 --redo grid

Why the workarounds, all measured on 2026cascmp_sf5m1 (the only match this has run on):
  - better_sampling's download() fetches video only, and detect_phases needs the audio, so the
    audio is fetched separately and muxed in.
  - split_views on the whole upload found one full-frame view: the title card before the match
    and the full-screen shot after it break its static-border test. It also caches per video
    stem, so a rerun returns the old answer without --no-cache. So split_views and detect_tags
    sample only the clock's run. This used to be a re-encoded copy cut to that run; the x264
    CRF 15 copy read ~1% fewer tags per frame over 17 broadcast views
    (homography/docs/tag_detection_research.md section 6), so now both read the original and
    frame numbers in their outputs count from its start.
  - That upload skips ~47 s of teleop (overlay clock 2:12 -> 1:25 at 40.2 s). detect_phases missed
    the endgame cue and put match_end 56 s late, and identify_fields' window end assumes an
    unbroken clock, so the grid takes endgame and the end from the clock itself.
Known limits: the grid imports drawing helpers from homography.debug and mtmct.debug (including
private ones), against the run-only rule for cross-module imports; field positions use only the
largest view's pose, so a robot seen only in a close-up isn't placed.
"""

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from collections import defaultdict, deque
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(__file__).resolve().parents[1] / "data"
BROADCAST_DATA = ROOT / "broadcast" / "data"
HOMOGRAPHY_DATA = ROOT / "homography" / "data"
YOLO_WEIGHTS = ROOT / "yolo" / "data" / "runs" / "version_26x_pose_polished" / "weights" / "best.pt"
YOLO_CONF = 0.2       # detections the tracker gets; the saved sf1m1 yolo run used this too
YOLO_RAW_CONF = 0.05  # detections kept for the raw panel
STEPS = ("video", "phases", "overlay", "homography", "tracks", "grid")
NEEDS = {"phases": {"video"}, "overlay": {"video", "phases"}, "homography": {"overlay"},
         "tracks": {"video"}, "grid": {"overlay", "homography", "tracks"}}


def sh(*args):
    """Run a module's CLI from the repo root with this interpreter; stop on failure."""
    print("\n>", "python", " ".join(str(a) for a in args), flush=True)
    subprocess.run([sys.executable, *map(str, args)], cwd=ROOT, check=True)


def ffmpeg(*args):
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *map(str, args)], check=True)


def has_audio(path: Path) -> bool:
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries",
                          "stream=index", "-of", "csv=p=0", str(path)], capture_output=True, text=True)
    return bool(out.stdout.strip())


def read_json(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def clock_secs(raw):
    try:
        m, s = raw.split(":")
        return int(m) * 60 + int(s)
    except (ValueError, AttributeError):
        return None


def clock_zero(match):
    """Video time the overlay clock first reads 0:00 after counting (None if it never does)."""
    start = match["window"].get("clock_start_sec", 0)
    zero = [e["t_sec"] for e in match["fields"].get("clock", {}).get("events", [])
            if e["raw"] == "0:00" and e["t_sec"] > start + 30]
    return zero[0] if zero else None


# ------------------------------------------------------------------------------------- steps

def video_path(key) -> Path:
    """The downloaded match video (YouTube's video and audio streams, muxed, not re-encoded)."""
    return DATA / f"{key}.mp4"


def link_to_root(key):
    """broadcast's read_overlay and identify_fields only look for <repo>/<match>.mp4. A hard link
    puts the video there without a second copy; a copy where hard links aren't possible."""
    src, dst = video_path(key), ROOT / f"{key}.mp4"
    if dst.exists():
        if dst.samefile(src):
            return
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copyfile(src, dst)


def step_video(key):
    import yt_dlp
    from better_sampling.match_data import download, tba_session
    m = tba_session().get(f"https://www.thebluealliance.com/api/v3/match/{key}", timeout=20).json()
    yt = next((v["key"] for v in m.get("videos") or [] if v["type"] == "youtube"), None)
    if yt is None:
        sys.exit(f"{key}: TBA lists no YouTube video")
    url = f"https://www.youtube.com/watch?v={yt}"
    video = download(url)
    opts = {"format": "ba[ext=m4a]/ba", "outtmpl": str(video.with_name(f"{video.stem}_audio.%(ext)s")),
            "quiet": True, "no_warnings": True, "noplaylist": True}
    with yt_dlp.YoutubeDL(opts) as y:
        audio = Path(y.prepare_filename(y.extract_info(url, download=False)))
        if not audio.exists():
            y.download([url])
    root = ROOT / f"{key}.mp4"
    if root.exists():
        root.unlink()  # may be a hard link to the file about to be rewritten
    ffmpeg("-i", video, "-i", audio, "-map", "0:v:0", "-map", "1:a:0", "-c", "copy", video_path(key))
    link_to_root(key)


def step_phases(key):
    sh("-m", "broadcast.run.detect_phases", "--video", f"{key}.mp4", "--year", key[:4], "--save")


def step_overlay(key):
    sh("-m", "broadcast.run.detect_overlay", "--video", f"{key}.mp4", "--save")
    sh("-m", "broadcast.run.read_overlay", "--match", key, "--save")
    sh("-m", "broadcast.run.identify_fields", "--match", key, "--save")


def clock_fractions(key):
    """The clock's first read to just before its 0:00, as fractions of the video's frames (what
    split_views' and detect_tags' --sample-start/--sample-end take), so every sampled frame has
    the in-match layout."""
    match = read_json(BROADCAST_DATA / f"{key}_match.json")
    t0 = match["window"]["clock_start_sec"]
    t1 = (clock_zero(match) or match["window"]["end_sec"]) - 0.5
    cap = cv2.VideoCapture(str(video_path(key)))
    dur = cap.get(cv2.CAP_PROP_FRAME_COUNT) / cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    print(f"homography samples {t0:.1f}-{t1:.1f}s of {dur:.1f}s", flush=True)
    return f"{t0 / dur:.5f}", f"{t1 / dur:.5f}"


def step_homography(key):
    lo, hi = clock_fractions(key)
    v = video_path(key)
    sh("-m", "broadcast.run.split_views", "--video", v, "--no-cache", "--sample-start", lo, "--sample-end", hi)
    sh("-m", "homography.run.detect_tags", "--video", v, "--sample-start", lo, "--sample-end", hi)
    sh("-m", "homography.run.solve_pose", "--video", v, "--refit")


class YoloSpotter:
    """The YOLO26-L pose model behind the interface mtmct's tracker takes from hrnet's
    RobotSpotter: frame -> [(x, y, alliance, score)], the keypoint as the robot's dot."""

    def __init__(self):
        from ultralytics import YOLO
        self.model = YOLO(str(YOLO_WEIGHTS))
        self.raw = []  # per frame: [x, y, alliance, score, box x0, y0, x1, y1]

    def __call__(self, frame):
        r = self.model.predict(frame, imgsz=1088, conf=YOLO_RAW_CONF, verbose=False, max_det=60)[0]
        dets = []
        if r.boxes is not None and len(r.boxes):
            boxes, cls = r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy()
            conf, kp = r.boxes.conf.cpu().numpy(), r.keypoints.data.cpu().numpy()
            for j in range(len(cls)):
                dets.append([round(float(kp[j, 0, 0]), 1), round(float(kp[j, 0, 1]), 1),
                             self.model.names[int(cls[j])], round(float(conf[j]), 3),
                             *[round(float(v), 1) for v in boxes[j]]])
        self.raw.append(dets)
        return [tuple(d[:4]) for d in dets if d[3] >= YOLO_CONF]


def step_tracks(key):
    from better_sampling.match_data import match_teams, tba_session
    from mtmct.run.track_robots import battery_problem, run_match
    from ocr.run.team_scorer import TeamScorer
    if problem := battery_problem():
        sys.exit(f"Not starting tracking: {problem}")
    alliances = match_teams(tba_session(), key)
    spotter = YoloSpotter()
    run_match(key, video_path(key), alliances, spotter, TeamScorer())
    (DATA / f"{key}_yolo_raw.json").write_text(json.dumps({"conf_used": YOLO_CONF, "frames": spotter.raw}))


# -------------------------------------------------------------------------------------- grid

def step_grid(key):
    from better_sampling.match_data import sample_frames
    from broadcast.run.layouts import layout_for
    from homography.debug.overlay_field import (COLOR_PROJECTED_SEEN, COLOR_PROJECTED_UNSEEN, _draw_quad,
                                                _project, _project_segment_clipped, _tag_corners_field,
                                                load_or_estimate_K)
    from mtmct.debug.render_tracks import ALLIANCE_BGR, draw_tag
    from mtmct.run import track_robots
    from mtmct.run.tracker import DUP_DIST, FPS, frames_index
    from pipelines.run import field_diagram

    PW, PH = 960, 540
    FONT = cv2.FONT_HERSHEY_SIMPLEX
    video = video_path(key)
    views = read_json(BROADCAST_DATA / f"{key}_views.json")["views"]
    phases = read_json(BROADCAST_DATA / f"{key}_phases.json")["phases"]
    match = read_json(BROADCAST_DATA / f"{key}_match.json")
    poses = read_json(HOMOGRAPHY_DATA / "detections" / f"{key}_poses.json")
    intr_path = HOMOGRAPHY_DATA / "calibration" / f"{key}_intrinsics.json"
    field = read_json(HOMOGRAPHY_DATA / "field" / f"{key[:4]}_tags.json")
    FL, FW, TAGS = field["field_length_m"], field["field_width_m"], field["tags"]
    raw_saved = read_json(DATA / f"{key}_yolo_raw.json")
    raw, conf_used = raw_saved["frames"], raw_saved["conf_used"]
    saved = read_json(track_robots.OUT_DIR / f"{key}.json")
    tracks = track_robots.tracks_from_saved(saved)
    noise = set(saved["noise"])
    shown = {tid: t for tid, t in tracks.items() if tid not in noise}
    labels = {int(tid): tuple(lab) for tid, lab in saved["labels"].items()}
    alliance_of = {t: side for side, ts in saved["teams"].items() for t in ts}
    per_frame = frames_index(shown)
    read_at = {(r["frame"], r["track"]): r for r in saved["reads"]}
    layout = layout_for(key)
    fields = match["fields"]
    regions = {r["region"]: r for r in match["regions"]}
    roles = {k: v for k, v in fields.items() if isinstance(v, dict) and v.get("events")}

    cams = {}  # view -> (box, K, dist, R, t)
    for v in views:
        if v["name"] in poses:
            K, d = load_or_estimate_K(intr_path, v["name"], v["box"], 70.0, None)
            R, _ = cv2.Rodrigues(np.array(poses[v["name"]]["rvec"], float))
            cams[v["name"]] = (v["box"], K, d, R, np.array(poses[v["name"]]["tvec_m"], float))
    main_view = max(views, key=lambda v: v["fraction"])["name"]
    if main_view not in cams:
        sys.exit(f"{key}: the largest view ({main_view}) has no solved pose; nothing to place robots with")

    def to_field(x, y, cam):
        """Frame pixel on the carpet -> field (x, y) m: the pixel's ray meets the z=0 plane."""
        (x0, y0, x1, y1), K, d, R, t = cam
        if not (x0 <= x < x1 and y0 <= y < y1):
            return None
        n = cv2.undistortPoints(np.array([[[x - x0, y - y0]]], float), K, d).reshape(2)
        c, ray = -R.T @ t, R.T @ np.array([n[0], n[1], 1.0])
        if abs(ray[2]) < 1e-9 or -c[2] / ray[2] <= 0:
            return None
        p = c + (-c[2] / ray[2]) * ray
        return float(p[0]), float(p[1])

    def active(events, t):
        """The overlay value showing at video time t."""
        best = None
        for e in events:
            if e["t_sec"] > t:
                break
            best = e
        return best

    zero = clock_zero(match)

    def phase_at(t):
        """Auto and the auto->teleop gap from the audio cues; endgame (last 30 s) and the end
        from the overlay clock (see the module docstring for why)."""
        if zero is not None and t >= zero:
            return "post-match"
        for k, name in (("auto_start", "pre-match"), ("auto_end", "AUTO"), ("teleop_start", "auto->teleop")):
            if k in phases and t < phases[k]:
                return name
        e = active(fields.get("clock", {}).get("events", []), t)
        c = clock_secs(e["raw"]) if e else None
        return "ENDGAME" if c is not None and c <= 30 else "TELEOP"

    def banner(img, lines, bottom=False):
        h = 8 + 22 * len(lines)
        top = img.shape[0] - h if bottom else 0
        over = img.copy()
        cv2.rectangle(over, (0, top), (img.shape[1], top + h), (0, 0, 0), -1)
        cv2.addWeighted(over, 0.65, img, 0.35, 0, img)
        for k, s in enumerate(lines):
            cv2.putText(img, s, (8, top + 20 + 22 * k), FONT, 0.55, (255, 255, 255), 1, cv2.LINE_AA)

    def draw_field_lines(crop, K, R, t, d, size):
        c = [np.array(p, float) for p in ([0, 0, 0], [FL, 0, 0], [FL, FW, 0], [0, FW, 0])]
        segs = [(c[k], c[(k + 1) % 4]) for k in range(4)] + [(np.array([FL / 2, 0, 0]), np.array([FL / 2, FW, 0]))]
        for k, (a, b) in enumerate(segs):
            seg = _project_segment_clipped(a, b, K, R, t, d, size)
            if seg is not None:
                cv2.line(crop, tuple(seg[0].astype(np.int32)), tuple(seg[1].astype(np.int32)), (0, 140, 255),
                         5 if k < 4 else 3, cv2.LINE_AA)

    # Field panel: the diagram rotated 180 deg from the drawing (red on the right, as the
    # broadcast's main camera sees it, at the owner's request); labels are drawn upright on top.
    top_margin = 52
    DW = PW - 16
    DH = round(DW * field_diagram.H0 / field_diagram.W0)
    DX0, DY0 = 8, top_margin + (PH - top_margin - DH) // 2
    diagram = np.full((PH, PW, 3), 245, np.uint8)
    diagram[DY0:DY0 + DH, DX0:DX0 + DW] = cv2.rotate(field_diagram.render(DW, DH), cv2.ROTATE_180)
    cv2.rectangle(diagram, (DX0 - 1, DY0 - 1), (DX0 + DW, DY0 + DH), (120, 120, 120), 1)

    def fpx(x, y):
        u, v = field_diagram.field_to_diagram(x, y, DW, DH)
        return int(round(DX0 + DW - u)), int(round(DY0 + DH - v))

    def field_panel(robots, trails):
        img = diagram.copy()
        for team, pts in trails.items():
            p = [fpx(*q) for q in pts]
            for a, b in zip(p, p[1:]):
                cv2.line(img, a, b, ALLIANCE_BGR[alliance_of[team]], 3, cv2.LINE_AA)
        for team, (fx, fy), how in robots:
            c = fpx(fx, fy)
            cv2.circle(img, c, 11, ALLIANCE_BGR[alliance_of[team]] if team else (130, 130, 130), -1, cv2.LINE_AA)
            cv2.circle(img, c, 11, (0, 0, 0), 2, cv2.LINE_AA)
            txt = (team + ("*" if how != "read" else "")) if team else "?"
            (tw, _), _ = cv2.getTextSize(txt, FONT, 0.65, 2)
            org = (c[0] - tw // 2, c[1] - 17)
            cv2.putText(img, txt, org, FONT, 0.65, (255, 255, 255), 5, cv2.LINE_AA)
            cv2.putText(img, txt, org, FONT, 0.65, (0, 0, 0), 2, cv2.LINE_AA)
        named = sorted(r[0] for r in robots if r[0])
        banner(img, [f"Field coordinates: robot dots projected through the {main_view} camera pose; trails = last 2 s",
                     f"on field now: {', '.join(named) or '-'}   (* = named by inference, not a read)"])
        return img

    # Only the match itself: after the clock's 0:00 the broadcast cuts to a full-screen shot,
    # where the view split, the layout and the poses no longer apply.
    t_start = max(0.0, match["window"].get("start_sec", 0.0) - 2.0)
    t_end = (zero if zero is not None else match["window"].get("end_sec", 1e9)) + 2.0
    cap = cv2.VideoCapture(str(video))
    out_fps = cap.get(cv2.CAP_PROP_FPS) / max(1, round(cap.get(cv2.CAP_PROP_FPS) / FPS))
    cap.release()
    trail_hist = defaultdict(lambda: deque(maxlen=int(2 * FPS)))
    writer, first_t = None, None
    with tempfile.TemporaryDirectory() as td:
        silent = Path(td) / "grid_silent.mp4"
        for i, (t_s, frame) in enumerate(sample_frames(video, FPS)):
            if t_s > t_end:
                break
            if t_s < t_start:
                continue
            first_t = t_s if first_t is None else first_t
            H, W = frame.shape[:2]

            # top left: broadcast + homography
            tl = frame.copy()
            for v in views:
                x0, y0, x1, y1 = v["box"]
                if v["name"] in cams:
                    _, K, d, R, t = cams[v["name"]]
                    crop, size = tl[y0:y1, x0:x1], (x1 - x0, y1 - y0)
                    draw_field_lines(crop, K, R, t, d, size)
                    used = set(poses[v["name"]].get("tag_residuals", {}))
                    for tid, tag in TAGS.items():
                        uv = _project(_tag_corners_field(tag), K, R, t, d, size)
                        if uv is not None:
                            seen = tid in used
                            _draw_quad(crop, uv, COLOR_PROJECTED_SEEN if seen else COLOR_PROJECTED_UNSEEN,
                                       3 if seen else 2, label=tid)
                cv2.rectangle(tl, (x0 + 2, y0 + 2), (x1 - 3, y1 - 3), (255, 255, 0), 3)
                solved = f"pose {poses[v['name']]['rms_reproj_px']:.1f}px" if v["name"] in poses else "no pose"
                cv2.putText(tl, f"{v['name']} ({solved})", (x0 + 12, y1 - 16), FONT, 1.1, (255, 255, 0), 3, cv2.LINE_AA)
            shown_vals = []
            for role, f in roles.items():
                e, r = active(f["events"], t_s), regions.get(f.get("region"))
                if r:
                    x0, y0, x1, y1 = r["box"]
                    cv2.rectangle(tl, (x0 - 3, y0 - 3), (x1 + 3, y1 + 3), (0, 255, 0), 3)
                    cv2.putText(tl, role, (x0, y1 + 30), FONT, 0.9, (0, 255, 0), 2, cv2.LINE_AA)
                shown_vals.append(f"{role}={e['raw'] if e else '-'}")
            tl = cv2.resize(tl, (PW, PH), interpolation=cv2.INTER_AREA)
            banner(tl, [f"Broadcast + homography   t={t_s:6.1f}s   phase: {phase_at(t_s)}",
                        "overlay read: " + "  ".join(shown_vals),
                        "cyan = camera views split   green = overlay fields   orange = field edge + tags from pose"],
                   bottom=True)

            # top right: raw YOLO pose
            tr = frame.copy()
            dets = raw[i] if i < len(raw) else []
            for x, y, cls, s, bx0, by0, bx1, by1 in (dd[:4] + dd[-4:] for dd in dets):
                if s < 0.1:
                    continue
                col = ALLIANCE_BGR[cls] if s >= conf_used else (140, 140, 140)
                cv2.rectangle(tr, (int(bx0), int(by0)), (int(bx1), int(by1)), col, 3 if s >= conf_used else 1)
                cv2.circle(tr, (int(x), int(y)), 8, col, -1)
                cv2.putText(tr, f"{s:.2f}", (int(bx0) + 2, int(by0) - 6), FONT, 0.9, col, 2, cv2.LINE_AA)
            tr = cv2.resize(tr, (PW, PH), interpolation=cv2.INTER_AREA)
            n_hi = sum(1 for dd in dets if dd[3] >= conf_used)
            n_lo = sum(1 for dd in dets if 0.1 <= dd[3] < conf_used)
            banner(tr, [f"YOLO26-L pose, raw (whole frame): {n_hi} dets >= {conf_used} (bold), "
                        f"{n_lo} at 0.1-{conf_used} (grey)",
                        "box + keypoint per detection, colour = predicted alliance"])

            # bottom left: cleaned tracks + OCR names
            bl = frame.copy()
            no_go = layout.overlay_px(W, H)
            drawn, placed, robots = [], [], []
            for tid, x, y in sorted((e for e in per_frame.get(i, []) if e[0] in shown),
                                    key=lambda e: -len(shown[e[0]].points)):
                team, how, _ = labels.get(tid, (None, None, None))
                if any(math.hypot(x - dx, y - dy) < DUP_DIST and (team is None or dt == team)
                       for dt, dx, dy in drawn):
                    continue  # one tag per robot even when two tracks sit on it
                drawn.append((team, x, y))
                r = read_at.get((i, tid))
                if r is not None:
                    cv2.polylines(bl, [np.asarray(r["quad"], np.int32)], True, (0, 255, 255), 3)
                col = ALLIANCE_BGR[alliance_of[team]] if team else (150, 150, 150)
                draw_tag(bl, int(x), int(y), (team + ("*" if how != "read" else "")) if team else "?",
                         col, r is not None, no_go, placed)
                p = to_field(x, y, cams[main_view])
                if p is not None:
                    robots.append((team, p, how))
            bl = cv2.resize(bl, (PW, PH), interpolation=cv2.INTER_AREA)
            banner(bl, [f"Cleaned tracks + OCR names: {len(drawn)} robots shown (spotter noise removed)",
                        "yellow box = bumper read this frame   * = named by inference   ? = unnamed track"])

            # bottom right: field coordinates
            here = {team for team, _, _ in robots if team}
            for team, p, _ in robots:
                if team:
                    trail_hist[team].append(p)
            for team in list(trail_hist):
                if team not in here and trail_hist[team]:
                    trail_hist[team].popleft()
            br = field_panel(robots, {k: list(v) for k, v in trail_hist.items() if len(v) > 1})

            grid = np.vstack([np.hstack([tl, tr]), np.hstack([bl, br])])
            cv2.line(grid, (PW, 0), (PW, 2 * PH), (255, 255, 255), 2)
            cv2.line(grid, (0, PH), (2 * PW, PH), (255, 255, 255), 2)
            if writer is None:
                writer = cv2.VideoWriter(str(silent), cv2.VideoWriter_fourcc(*"mp4v"), out_fps, (2 * PW, 2 * PH))
            writer.write(grid)
            if i % 300 == 0:
                print(f"  grid: frame {i} ({t_s:.0f}s)", flush=True)
        writer.release()
        out = DATA / f"{key}_grid.mp4"
        ffmpeg("-i", silent, "-ss", f"{first_t:.4f}", "-i", video, "-map", "0:v:0", "-map", "1:a:0",
               "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p",
               "-c:a", "aac", "-b:a", "128k", "-shortest", "-movflags", "+faststart", out)
    print(f"grid: {first_t:.1f}-{t_s:.1f}s of video -> {out}", flush=True)


# -------------------------------------------------------------------------------------- main

def outputs_exist(key, step):
    from mtmct.run.track_robots import OUT_DIR as TRACKS_DIR
    video = video_path(key)
    return {
        "video": lambda: video.exists() and has_audio(video) and (ROOT / f"{key}.mp4").exists(),
        "phases": lambda: (BROADCAST_DATA / f"{key}_phases.json").exists(),
        "overlay": lambda: (BROADCAST_DATA / f"{key}_match.json").exists(),
        "homography": lambda: bool(read_json(HOMOGRAPHY_DATA / "detections" / f"{key}_poses.json")),
        "tracks": lambda: (TRACKS_DIR / f"{key}.json").exists() and (DATA / f"{key}_yolo_raw.json").exists(),
        "grid": lambda: (DATA / f"{key}_grid.mp4").exists(),
    }[step]()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("match_key", help="TBA match key, e.g. 2026cascmp_sf5m1")
    ap.add_argument("--redo", default="", help=f"comma-separated steps to run again ({', '.join(STEPS)}, or all)")
    args = ap.parse_args()
    redo = set(STEPS) if args.redo == "all" else set(filter(None, args.redo.split(",")))
    if redo - set(STEPS):
        sys.exit(f"unknown step(s) {sorted(redo - set(STEPS))}; steps are {', '.join(STEPS)}")
    key = args.match_key
    DATA.mkdir(parents=True, exist_ok=True)
    ran = set()
    for step in STEPS:
        if step in redo or NEEDS.get(step, set()) & ran or not outputs_exist(key, step):
            print(f"\n===== {step}", flush=True)
            globals()[f"step_{step}"](key)
            ran.add(step)
        else:
            print(f"===== {step}: output exists, skipped", flush=True)


if __name__ == "__main__":
    main()
