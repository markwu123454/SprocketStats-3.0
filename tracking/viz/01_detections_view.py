#!/usr/bin/env python3
"""
Viz 01 — Overlay detections and live track IDs on the match video.

Shows:
  • YOLO bounding boxes (solid border, alliance colour)
  • HRNet raw peaks as small filled dots inside/near their box
    — diamond shape when field_source=="hrnet", circle when bbox fallback
  • Fused field-position dot at the ground-contact point used by the tracker
  • Smoothed track ring + track ID for every active track
  • Short trail (last N frames) behind each active track

Controls:
  SPACE       pause / resume
  A / D       step one detection-frame backward / forward (while paused)
  - / +       slow down / speed up playback
  B           toggle YOLO boxes on/off
  H           toggle raw HRNet peaks on/off
  Q / ESC     quit

Usage:
  python 01_detections_view.py
  python 01_detections_view.py --match match2 --scale 0.75
  python 01_detections_view.py --match match2 --start 30
"""
import argparse, collections, json, pathlib
import cv2
import numpy as np

ROOT    = pathlib.Path(__file__).parent.parent   # tracking/
PROJECT = ROOT.parent                             # repo root

TRAIL_LEN  = 20     # frames of history to draw
DOT_R      = 7      # raw detection dot radius
FONT       = cv2.FONT_HERSHEY_SIMPLEX

# BGR colours
C_BBOX_B  = (220, 140,   0)   # blue YOLO bbox border
C_BBOX_R  = (  0,  60, 220)   # red  YOLO bbox border
C_HRNET_B = (255, 210,  80)   # blue HRNet raw peak dot
C_HRNET_R = ( 80, 120, 255)   # red  HRNet raw peak dot
C_BDET    = (200,  80,   0)   # blue fused position dot
C_RDET    = (  0,  50, 210)   # red  fused position dot
C_BTRK    = (255, 200,   0)   # blue track ring / label
C_RTRK    = (  0, 140, 255)   # red  track ring / label
C_BTRAIL  = ( 90, 130, 180)
C_RTRAIL  = ( 60, 100, 200)


# ── camera / geometry ─────────────────────────────────────────────────────────

def load_camera(match, view="main"):
    poses  = json.loads((PROJECT / "homography" / "data" / "detections" /
                         f"{match}_poses.json").read_text())[view]
    intrin = json.loads((PROJECT / "homography" / "data" / "calibration" /
                         f"{match}_intrinsics.json").read_text())[view]
    K    = np.array(intrin["K"],    dtype=np.float64)
    dist = np.array(intrin["dist"], dtype=np.float64)
    rvec = np.array(poses["rvec"],  dtype=np.float64).reshape(3, 1)
    tvec = np.array(poses["tvec_m"], dtype=np.float64).reshape(3, 1)
    return K, dist, rvec, tvec


def project(field_xy, K, dist, rvec, tvec):
    """Project list of (x_m, y_m) field points onto the full camera frame."""
    if not field_xy:
        return []
    pts3d = np.array([[x, y, 0.0] for x, y in field_xy], dtype=np.float64)
    imgpts, _ = cv2.projectPoints(pts3d, rvec, tvec, K, dist)
    return [(int(p[0, 0]), int(p[0, 1])) for p in imgpts]


# ── index loading ─────────────────────────────────────────────────────────────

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


# ── drawing ───────────────────────────────────────────────────────────────────

def draw_on(frame, det_rec, trk_list, trail_pts, K, dist, rvec, tvec,
            cx0, cy0, show_boxes=True, show_hrnet=True):
    h, w = frame.shape[:2]

    def clamp(px, py):
        return 0 <= px < w and 0 <= py < h

    # ── Trails (behind everything) ────────────────────────────────────────────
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

    # ── YOLO bounding boxes ───────────────────────────────────────────────────
    if show_boxes:
        for yb in det_rec.get("yolo_raw", []):
            col  = C_BBOX_B if yb["alliance"] == "blue" else C_BBOX_R
            x1, y1, x2, y2 = yb["bbox"]
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 0), 3)
            cv2.rectangle(frame, (x1, y1), (x2, y2), col,       2)
            # confidence label top-left corner of box
            lbl = f"{yb['conf']:.2f}"
            cv2.putText(frame, lbl, (x1 + 3, y1 + 14),
                        FONT, 0.45, (0, 0, 0), 2, cv2.LINE_AA)
            cv2.putText(frame, lbl, (x1 + 3, y1 + 14),
                        FONT, 0.45, col,       1, cv2.LINE_AA)

    # ── Raw HRNet peaks (crop-pixel space, no projection needed) ─────────────
    if show_hrnet:
        for hp in det_rec.get("hrnet_raw", []):
            col = C_HRNET_B if hp["alliance"] == "blue" else C_HRNET_R
            hx, hy = int(hp["x_crop"]), int(hp["y_crop"])
            # small diamond
            r = 5
            pts_d = np.array([[hx, hy-r], [hx+r, hy],
                               [hx, hy+r], [hx-r, hy]], np.int32)
            cv2.fillPoly(frame, [pts_d], col)
            cv2.polylines(frame, [pts_d], True, (0, 0, 0), 1)

    # ── Fused field-position dots ─────────────────────────────────────────────
    for alliance, col in (("blue", C_BDET), ("red", C_RDET)):
        for d in det_rec.get(alliance, []):
            pxs = project([(d["x"], d["y"])], K, dist, rvec, tvec)
            if not pxs:
                continue
            px, py = pxs[0][0] - cx0, pxs[0][1] - cy0
            # hollow square for bbox-fallback positions, filled circle for hrnet
            if d.get("field_source") == "bbox":
                r = DOT_R - 1
                cv2.rectangle(frame, (px-r, py-r), (px+r, py+r), (0,0,0), -1)
                cv2.rectangle(frame, (px-r, py-r), (px+r, py+r), col,     2)
            else:
                cv2.circle(frame, (px, py), DOT_R + 2, (0, 0, 0), -1)
                cv2.circle(frame, (px, py), DOT_R,     col,        -1)

    # ── Smoothed track rings + ID labels ─────────────────────────────────────
    for tr in trk_list:
        col = C_BTRK if tr["alliance"] == "blue" else C_RTRK
        pxs = project([(tr["x"], tr["y"])], K, dist, rvec, tvec)
        if not pxs:
            continue
        px, py = pxs[0][0] - cx0, pxs[0][1] - cy0
        cv2.circle(frame, (px, py), DOT_R + 5, col, 2)

        tid = str(tr["track_id"])
        (tw, th), _ = cv2.getTextSize(tid, FONT, 0.5, 1)
        bx, by = px + 8, py - 4
        cv2.rectangle(frame, (bx - 1, by - th - 2), (bx + tw + 2, by + 2),
                      (0, 0, 0), -1)
        cv2.putText(frame, tid, (bx, by), FONT, 0.5, col, 1, cv2.LINE_AA)


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--match",  default="match2")
    ap.add_argument("--video",  default=None)
    ap.add_argument("--view",   default="main")
    ap.add_argument("--scale",  type=float, default=0.75)
    ap.add_argument("--start",  type=float, default=0.0,
                    help="start at this time in seconds")
    args = ap.parse_args()

    match = args.match
    video = pathlib.Path(args.video) if args.video else PROJECT / f"{match}.mp4"

    print("[load] detections …")
    det_recs = load_jsonl(ROOT / "data" / f"{match}_detections.jsonl")
    det_by_frame = {r["frame"]: r for r in det_recs}
    det_frames = sorted(det_by_frame)
    print(f"       {len(det_frames)} frames, "
          f"t={det_recs[0]['t']:.1f}s – {det_recs[-1]['t']:.1f}s")

    print("[load] tracks …")
    trk_recs = load_jsonl(ROOT / "data" / f"{match}_tracks.jsonl")
    trk_by_frame = {r["frame"]: r["tracks"] for r in trk_recs}
    print(f"       {len(trk_by_frame)} frames")

    K, dist, rvec, tvec = load_camera(match, args.view)
    profile   = json.loads((PROJECT / "homography" / "data" / "profiles" /
                             f"{match}_layout.json").read_text())
    view_meta = next((v for v in profile["views"] if v["name"] == args.view), None)
    if view_meta is None and args.view == "main":
        # view0/view1/... names aren't size-ordered (see tracking/pipeline/
        # 01_extract.py's identical fallback) -- use the dominant crop.
        view_meta = max(profile["views"], key=lambda v: v.get("fraction", 0))
    cx0, cy0, cx1, cy1 = view_meta["box"]

    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    # stride between consecutive detection frames (in video frames)
    stride = (det_frames[1] - det_frames[0]) if len(det_frames) > 1 else 3
    # playback delay: show each detection frame for its real-time duration
    base_delay = max(1, int(1000 * stride / fps))

    det_idx = 0
    if args.start > 0:
        for i, f in enumerate(det_frames):
            if det_by_frame[f]["t"] >= args.start:
                det_idx = i
                break

    paused      = False
    delay_ms    = base_delay
    speed_label = "1×"
    show_boxes  = True
    show_hrnet  = True

    print("\nSPACE=pause  A/D=step  -/+=speed  B=boxes  H=hrnet  Q/ESC=quit\n")

    while True:
        det_idx = max(0, min(det_idx, len(det_frames) - 1))
        frame_no = det_frames[det_idx]
        det_rec  = det_by_frame[frame_no]
        trk_list = trk_by_frame.get(frame_no, [])

        # Build trail: last TRAIL_LEN detection frames up to current
        trail_pts: dict = collections.defaultdict(list)
        for i in range(max(0, det_idx - TRAIL_LEN), det_idx + 1):
            f = det_frames[i]
            for tr in trk_by_frame.get(f, []):
                trail_pts[tr["track_id"]].append(
                    (tr["x"], tr["y"], tr["alliance"]))

        # Read frame from video
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_no)
        ok, frame = cap.read()
        if not ok:
            frame = np.zeros((cy1 - cy0, cx1 - cx0, 3), dtype=np.uint8)
            paused = True
        else:
            frame = frame[cy0:cy1, cx0:cx1].copy()

        draw_on(frame, det_rec, trk_list, trail_pts, K, dist, rvec, tvec,
                cx0, cy0, show_boxes=show_boxes, show_hrnet=show_hrnet)

        # HUD
        n_yolo = len(det_rec.get("yolo_raw", []))
        n_hrnet= len(det_rec.get("hrnet_raw", []))
        n_blue = len(det_rec.get("blue", []))
        n_red  = len(det_rec.get("red",  []))
        n_trk  = len(trk_list)
        toggles = f"[{'B' if show_boxes else 'b'}{'H' if show_hrnet else 'h'}]"
        hud = (f"t={det_rec['t']:.1f}s  fr={frame_no}  "
               f"yolo:{n_yolo} hrnet:{n_hrnet}  "
               f"fused B:{n_blue} R:{n_red}  trk:{n_trk}  "
               f"[{speed_label}]{toggles}")
        cv2.putText(frame, hud, (6, 20), FONT, 0.5, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(frame, hud, (6, 20), FONT, 0.5, (230, 230, 230), 1, cv2.LINE_AA)
        if paused:
            cv2.putText(frame, "PAUSED", (6, 44), FONT, 0.65,
                        (0, 220, 255), 2, cv2.LINE_AA)

        # Display
        if args.scale != 1.0:
            h, w = frame.shape[:2]
            frame = cv2.resize(frame, (int(w * args.scale), int(h * args.scale)))

        cv2.imshow(f"tracking viz — {match}", frame)
        key = cv2.waitKey(1 if paused else delay_ms) & 0xFF

        if key in (ord('q'), 27):
            break
        elif key == ord(' '):
            paused = not paused
        elif key in (ord('a'), 81):   # A or left-arrow
            det_idx -= 1
            paused = True
        elif key in (ord('d'), 83):   # D or right-arrow
            det_idx += 1
            paused = True
        elif key == ord('-'):
            delay_ms = min(delay_ms * 2, 3000)
            speed_label = f"{base_delay/delay_ms:.2g}×"
        elif key in (ord('+'), ord('=')):
            delay_ms = max(1, delay_ms // 2)
            speed_label = f"{base_delay/delay_ms:.2g}×"
        elif key == ord('b'):
            show_boxes = not show_boxes
        elif key == ord('h'):
            show_hrnet = not show_hrnet
        elif not paused:
            det_idx += 1
            if det_idx >= len(det_frames):
                det_idx = len(det_frames) - 1
                paused = True

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
