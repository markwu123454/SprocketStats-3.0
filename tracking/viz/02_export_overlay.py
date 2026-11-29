#!/usr/bin/env python3
"""
Viz 02 — Render a standalone MP4 with every detection/tracking signal
overlaid, for reviewing what YOLO + ByteTrack + HRNet are doing without an
interactive session.

Shows everything 01_detections_view.py shows, plus:
  • Dead-zone shading (translucent red) — the field-structure occlusion mask
    03_reid.py computes from detection density. Camera is static for the
    whole match (confirmed true since the 2025 season — see
    project_tracking_pipeline memory), so this is one static projection,
    not recomputed per frame.
  • New-track-ID flash — a track's ring/label flashes bright yellow for its
    first FLASH_FRAMES frames. Every flash is a fragmentation event (a real
    robot got a fresh ID instead of keeping its old one); watching where
    these land relative to the dead-zone shading is the fast visual version
    of the open-field-vs-structure measurement in project_tracking_pipeline.

Usage:
  python 02_export_overlay.py --match match2
  python 02_export_overlay.py --match match2 --start 30 --end 60
  python 02_export_overlay.py --match match2 --scale 0.6 --out clip.mp4
"""
import argparse, json, pathlib, sys
import cv2
import numpy as np

ROOT    = pathlib.Path(__file__).parent.parent   # tracking/
PROJECT = ROOT.parent                             # repo root
sys.path.insert(0, str(ROOT / "pipeline"))

import importlib.util
_spec = importlib.util.spec_from_file_location("reid03", ROOT / "pipeline" / "03_reid.py")
reid03 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(reid03)

TRAIL_LEN     = 20
DOT_R         = 7
FLASH_FRAMES  = 6     # detection-frames a new track ID flashes for
FONT          = cv2.FONT_HERSHEY_SIMPLEX

C_BBOX_B  = (220, 140,   0)
C_BBOX_R  = (  0,  60, 220)
C_HRNET_B = (255, 210,  80)
C_HRNET_R = ( 80, 120, 255)
C_BDET    = (200,  80,   0)
C_RDET    = (  0,  50, 210)
C_BTRK    = (255, 200,   0)
C_RTRK    = (  0, 140, 255)
C_BTRAIL  = ( 90, 130, 180)
C_RTRAIL  = ( 60, 100, 200)
C_FLASH   = (  0, 240, 255)   # new-ID flash ring/label (BGR yellow)
C_DEADZONE= (  0,   0, 160)   # dead-zone shading fill (BGR dark red)


# ── camera / geometry ─────────────────────────────────────────────────────────

def load_camera(match, view="main"):
    poses  = json.loads((PROJECT / "homography" / "data" / "detections" /
                         f"{match}_poses.json").read_text())[view]
    intrin = json.loads((PROJECT / "homography" / "data" / "calibration" /
                         f"{match}_intrinsics.json").read_text())[view]
    K    = np.array(intrin["K"],    dtype=np.float64)
    dist = np.array(intrin["dist"], dtype=np.float64)
    rvec = np.array(poses["rvec"],   dtype=np.float64).reshape(3, 1)
    tvec = np.array(poses["tvec_m"], dtype=np.float64).reshape(3, 1)
    return K, dist, rvec, tvec


def resolve_view_box(profile, view_name):
    """Same view0/1/2 <-> main/bot_left/bot_right desync fallback as
    tracking/pipeline/01_extract.py -- see that file's comment for why."""
    view_meta = next((v for v in profile["views"] if v["name"] == view_name), None)
    if view_meta is None and view_name == "main":
        view_meta = max(profile["views"], key=lambda v: v.get("fraction", 0))
    return view_meta["box"]


def project(field_xy, K, dist, rvec, tvec):
    if not field_xy:
        return []
    pts3d = np.array([[x, y, 0.0] for x, y in field_xy], dtype=np.float64)
    imgpts, _ = cv2.projectPoints(pts3d, rvec, tvec, K, dist)
    return [(int(p[0, 0]), int(p[0, 1])) for p in imgpts]


def load_jsonl(path):
    records = []
    for line in open(path, encoding="utf-8"):
        s = line.strip()
        if s:
            try:
                records.append(json.loads(s))
            except Exception:
                pass
    return records


# ── dead-zone static overlay ────────────────────────────────────────────────

def build_dead_zone_layer(records, K, dist, rvec, tvec, cx0, cy0, w, h,
                          grid_res=0.3, thresh_frac=0.03, dilate=2):
    """
    Precompute one static (mask, alpha) pair for the crop's dead zones,
    projected once since the camera doesn't move for the whole match.
    Returns None if there's no usable detection data.
    """
    dead, x_min, y_min, res = reid03.build_dead_zone(
        records, grid_res, thresh_frac, dilate)
    if dead is None:
        return None

    mask = np.zeros((h, w), dtype=np.uint8)
    nx, ny = dead.shape
    xi, yi = np.where(dead)
    for i, j in zip(xi, yi):
        x0, y0 = x_min + i * res,       y_min + j * res
        x1, y1 = x_min + (i + 1) * res, y_min + (j + 1) * res
        corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
        pxs = project(corners, K, dist, rvec, tvec)
        pxs = np.array([[px - cx0, py - cy0] for px, py in pxs], dtype=np.int32)
        cv2.fillConvexPoly(mask, pxs, 1)
    return mask.astype(bool)


# ── drawing ───────────────────────────────────────────────────────────────────

def draw_frame(frame, det_rec, trk_list, trail_pts, new_id_age,
               K, dist, rvec, tvec, cx0, cy0, dead_mask, track_buffer):
    h, w = frame.shape[:2]

    if dead_mask is not None:
        blended = cv2.addWeighted(frame, 0.7, np.full_like(frame, C_DEADZONE), 0.3, 0)
        frame[dead_mask] = blended[dead_mask]

    def clamp(px, py):
        return 0 <= px < w and 0 <= py < h

    # Trails
    for tid, pts in trail_pts.items():
        if len(pts) < 2:
            continue
        alliance = pts[-1][2]
        tcol = C_BTRAIL if alliance == "blue" else C_RTRAIL
        pxs = project([(x, y) for x, y, _ in pts], K, dist, rvec, tvec)
        for i in range(1, len(pxs)):
            x0, y0 = pxs[i-1][0] - cx0, pxs[i-1][1] - cy0
            x1, y1 = pxs[i  ][0] - cx0, pxs[i  ][1] - cy0
            alpha = i / len(pxs)
            c = tuple(int(v * alpha) for v in tcol)
            if clamp(x0, y0) or clamp(x1, y1):
                cv2.line(frame, (x0, y0), (x1, y1), c, 1, cv2.LINE_AA)

    # YOLO boxes
    for yb in det_rec.get("yolo_raw", []):
        col = C_BBOX_B if yb["alliance"] == "blue" else C_BBOX_R
        x1, y1, x2, y2 = yb["bbox"]
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 0), 3)
        cv2.rectangle(frame, (x1, y1), (x2, y2), col,       2)
        lbl = f"{yb['conf']:.2f}"
        cv2.putText(frame, lbl, (x1 + 3, y1 + 14), FONT, 0.45, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(frame, lbl, (x1 + 3, y1 + 14), FONT, 0.45, col,       1, cv2.LINE_AA)

    # HRNet raw peaks
    for hp in det_rec.get("hrnet_raw", []):
        col = C_HRNET_B if hp["alliance"] == "blue" else C_HRNET_R
        hx, hy = int(hp["x_crop"]), int(hp["y_crop"])
        r = 5
        pts_d = np.array([[hx, hy-r], [hx+r, hy], [hx, hy+r], [hx-r, hy]], np.int32)
        cv2.fillPoly(frame, [pts_d], col)
        cv2.polylines(frame, [pts_d], True, (0, 0, 0), 1)

    # Fused field-position dots
    for alliance, col in (("blue", C_BDET), ("red", C_RDET)):
        for d in det_rec.get(alliance, []):
            pxs = project([(d["x"], d["y"])], K, dist, rvec, tvec)
            if not pxs:
                continue
            px, py = pxs[0][0] - cx0, pxs[0][1] - cy0
            if d.get("field_source") == "bbox":
                r = DOT_R - 1
                cv2.rectangle(frame, (px-r, py-r), (px+r, py+r), (0,0,0), -1)
                cv2.rectangle(frame, (px-r, py-r), (px+r, py+r), col,     2)
            else:
                cv2.circle(frame, (px, py), DOT_R + 2, (0, 0, 0), -1)
                cv2.circle(frame, (px, py), DOT_R,     col,        -1)

    # Track rings + ID labels, flashing yellow for freshly-born IDs
    for tr in trk_list:
        is_new = new_id_age.get(tr["track_id"], 999) < FLASH_FRAMES
        col = C_FLASH if is_new else (C_BTRK if tr["alliance"] == "blue" else C_RTRK)
        pxs = project([(tr["x"], tr["y"])], K, dist, rvec, tvec)
        if not pxs:
            continue
        px, py = pxs[0][0] - cx0, pxs[0][1] - cy0
        cv2.circle(frame, (px, py), DOT_R + 5, col, 3 if is_new else 2)

        tid = str(tr["track_id"]) + (" NEW" if is_new else "")
        (tw, th), _ = cv2.getTextSize(tid, FONT, 0.5, 1)
        bx, by = px + 8, py - 4
        cv2.rectangle(frame, (bx - 1, by - th - 2), (bx + tw + 2, by + 2), (0, 0, 0), -1)
        cv2.putText(frame, tid, (bx, by), FONT, 0.5, col, 1, cv2.LINE_AA)

    return frame


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--match", default="match2")
    ap.add_argument("--video", default=None)
    ap.add_argument("--view",  default="main")
    ap.add_argument("--out",   default=None)
    ap.add_argument("--start", type=float, default=None, help="clip start (s)")
    ap.add_argument("--end",   type=float, default=None, help="clip end (s)")
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--no-deadzone", action="store_true")
    ap.add_argument("--track-buffer", type=int, default=80,
                    help="value used for this run's HUD label only "
                         "(informational -- doesn't affect already-computed tracks)")
    args = ap.parse_args()

    match = args.match
    video = pathlib.Path(args.video) if args.video else PROJECT / f"{match}.mp4"
    out_path = pathlib.Path(args.out) if args.out else ROOT / "data" / f"{match}_overlay.mp4"

    print("[load] detections + tracks ...")
    det_recs = load_jsonl(ROOT / "data" / f"{match}_detections.jsonl")
    trk_recs = load_jsonl(ROOT / "data" / f"{match}_tracks.jsonl")
    det_by_frame = {r["frame"]: r for r in det_recs}
    trk_by_frame = {r["frame"]: r["tracks"] for r in trk_recs}
    det_frames = sorted(det_by_frame)

    if args.start is not None:
        det_frames = [f for f in det_frames if det_by_frame[f]["t"] >= args.start]
    if args.end is not None:
        det_frames = [f for f in det_frames if det_by_frame[f]["t"] <= args.end]
    if not det_frames:
        sys.exit("[error] no frames in requested range")
    print(f"       rendering {len(det_frames)} frames  "
          f"t={det_by_frame[det_frames[0]]['t']:.1f}s - "
          f"{det_by_frame[det_frames[-1]]['t']:.1f}s")

    K, dist, rvec, tvec = load_camera(match, args.view)
    profile = json.loads((PROJECT / "homography" / "data" / "profiles" /
                          f"{match}_layout.json").read_text())
    cx0, cy0, cx1, cy1 = resolve_view_box(profile, args.view)
    w, h = cx1 - cx0, cy1 - cy0

    dead_mask = None
    if not args.no_deadzone:
        print("[deadzone] projecting field-structure occlusion mask ...")
        dead_mask = build_dead_zone_layer(det_recs, K, dist, rvec, tvec, cx0, cy0, w, h)

    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    stride = (det_frames[1] - det_frames[0]) if len(det_frames) > 1 else 3
    out_fps = fps / stride

    out_w, out_h = int(w * args.scale), int(h * args.scale)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, out_fps, (out_w, out_h))
    if not writer.isOpened():
        sys.exit(f"[error] could not open VideoWriter for {out_path}")
    print(f"[out]   {out_path}  {out_w}x{out_h} @ {out_fps:.1f}fps")

    # Track new-ID age (frames since first appearance) for the flash effect,
    # and running counts of unique IDs seen so far per alliance.
    first_seen: dict = {}
    seen_ids = {"blue": set(), "red": set()}

    for idx, frame_no in enumerate(det_frames):
        det_rec = det_by_frame[frame_no]
        trk_list = trk_by_frame.get(frame_no, [])

        trail_pts: dict = {}
        for i in range(max(0, idx - TRAIL_LEN), idx + 1):
            f = det_frames[i]
            for tr in trk_by_frame.get(f, []):
                trail_pts.setdefault(tr["track_id"], []).append(
                    (tr["x"], tr["y"], tr["alliance"]))

        new_id_age = {}
        for tr in trk_list:
            tid = tr["track_id"]
            if tid not in first_seen:
                first_seen[tid] = idx
                seen_ids[tr["alliance"]].add(tid)
            new_id_age[tid] = idx - first_seen[tid]

        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_no)
        ok, frame = cap.read()
        if not ok:
            frame = np.zeros((h, w, 3), dtype=np.uint8)
        else:
            frame = frame[cy0:cy1, cx0:cx1].copy()

        draw_frame(frame, det_rec, trk_list, trail_pts, new_id_age,
                  K, dist, rvec, tvec, cx0, cy0, dead_mask, args.track_buffer)

        n_yolo = len(det_rec.get("yolo_raw", []))
        n_blue, n_red = len(det_rec.get("blue", [])), len(det_rec.get("red", []))
        n_new = sum(1 for a in new_id_age.values() if a == 0)
        hud1 = (f"t={det_rec['t']:6.1f}s  fr={frame_no:6d}  yolo:{n_yolo:2d}  "
                f"fused B:{n_blue} R:{n_red}  trk:{len(trk_list)}  "
                f"track_buffer={args.track_buffer}")
        hud2 = (f"unique IDs so far  blue:{len(seen_ids['blue']):3d}  "
                f"red:{len(seen_ids['red']):3d}"
                + (f"   *** {n_new} NEW ID(S) THIS FRAME ***" if n_new else ""))
        for y, text in ((20, hud1), (42, hud2)):
            cv2.putText(frame, text, (6, y), FONT, 0.5, (0, 0, 0), 2, cv2.LINE_AA)
            cv2.putText(frame, text, (6, y), FONT, 0.5, (230, 230, 230), 1, cv2.LINE_AA)

        if args.scale != 1.0:
            frame = cv2.resize(frame, (out_w, out_h))
        writer.write(frame)

        if (idx + 1) % 300 == 0:
            print(f"  {idx+1}/{len(det_frames)}")

    cap.release()
    writer.release()
    print(f"\n[done] {len(det_frames)} frames -> {out_path}")
    print(f"       total unique IDs: blue={len(seen_ids['blue'])}  red={len(seen_ids['red'])}")


if __name__ == "__main__":
    main()
