#!/usr/bin/env python3
"""
Step 1 — Extract per-frame robot detections from match video.

YOLO (2-class: blue/red) + ByteTrack provide bounding boxes with stable
track IDs.  HRNet heatmap peaks refine the field position when they land
inside a YOLO box; otherwise the box ground-contact point (cx, y2-20px) is
projected to field coordinates.

Outputs:
  tracking/data/<match>_detections.jsonl  — per-frame fused detections
  tracking/data/<match>_tracks.jsonl      — per-frame active tracks (same IDs)

Per-detection schema:
  {"track_id": K, "bbox": [x1,y1,x2,y2], "bbox_conf": f,
   "x": m, "y": m, "field_source": "hrnet"|"bbox",
   "hrnet_conf": f|null, "conf": f}

Usage:
  python 01_extract.py
  python 01_extract.py --match match2 --stride 3
  python 01_extract.py --match match2 --yolo-conf 0.25 --no-hrnet
"""
import argparse, json, pathlib, sys, time
import cv2
import numpy as np
import torch

ROOT    = pathlib.Path(__file__).parent.parent   # tracking/
PROJECT = ROOT.parent                             # repo root
sys.path.insert(0, str(PROJECT / "hrnet"))

from model import HeatmapNet, decode_peaks, CLASSES as HRNET_CLASSES

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

YOLO_CKPT_DEFAULT  = (PROJECT / "yolo" / "data" / "runs" /
                       "robot_detection_s" / "weights" / "best.pt")
HRNET_CKPT_DEFAULT = (PROJECT / "hrnet" / "data" / "frc" /
                       "checkpoints" / "best.pt")

ALLIANCE_NAMES = {0: "blue", 1: "red"}
GROUND_OFFSET_PX = 20   # pixels above bbox bottom edge for ground-contact point


# ── camera / geometry ─────────────────────────────────────────────────────────

def load_camera(match, view="main"):
    poses  = json.loads((PROJECT / "homography" / "data" / "detections" /
                         f"{match}_poses.json").read_text())[view]
    intrin = json.loads((PROJECT / "homography" / "data" / "calibration" /
                         f"{match}_intrinsics.json").read_text())[view]
    K    = np.array(intrin["K"],    dtype=np.float64)
    dist = np.array(intrin["dist"], dtype=np.float64)
    rvec = np.array(poses["rvec"],   dtype=np.float64)
    tvec = np.array(poses["tvec_m"], dtype=np.float64)
    R, _ = cv2.Rodrigues(rvec)
    return K, dist, R, tvec


def pixels_to_field(pixels_xy, K, dist, R, tvec, crop_x0=0, crop_y0=0):
    """
    Back-project pixel coords (crop-relative) onto the Z=0 field plane.
    Returns (N, 2) field coords in metres; failed rows are NaN.
    """
    if len(pixels_xy) == 0:
        return np.empty((0, 2), dtype=np.float64)

    full = pixels_xy.copy().astype(np.float32)
    full[:, 0] += crop_x0
    full[:, 1] += crop_y0

    norm = cv2.undistortPoints(full.reshape(-1, 1, 2), K, dist)

    Rt         = R.T
    cam_centre = -Rt @ tvec

    out = []
    for i in range(len(pixels_xy)):
        xn, yn    = norm[i, 0]
        ray_world = Rt @ np.array([xn, yn, 1.0])
        if abs(ray_world[2]) < 1e-9:
            out.append([np.nan, np.nan])
            continue
        lam = -cam_centre[2] / ray_world[2]
        if lam < 0:
            out.append([np.nan, np.nan])
            continue
        pt = cam_centre + lam * ray_world
        out.append([pt[0], pt[1]])

    return np.array(out, dtype=np.float64)


# ── ByteTrack config ──────────────────────────────────────────────────────────

def make_bytetrack_cfg(out_dir, effective_fps, high_thresh=0.25, low_thresh=0.10,
                       track_buffer=80):
    """
    Write a per-run ByteTrack YAML with Kalman frame_rate set to the actual
    effective fps (video_fps / stride) so motion predictions are correctly scaled.

    track_buffer default raised 40->80 (~2s->~4s at match2's ~20fps effective
    rate). Measured on match2 (2026-08-19): 64% of open-field track deaths had
    a same-alliance detection reappear within 1.5m/2s of the death position at
    high YOLO confidence (0.95-0.97) -- i.e. the robot was still being seen,
    ByteTrack just aged the track out right at the old ~2s boundary before
    re-associating it. See project_tracking_pipeline memory for the full
    measurement.
    """
    path = out_dir / "bytetrack_frc.yaml"
    lines = [
        "tracker_type: bytetrack",
        f"track_high_thresh: {high_thresh}",
        f"track_low_thresh: {low_thresh}",
        f"new_track_thresh: {high_thresh}",
        f"track_buffer: {track_buffer}",
        "match_thresh: 0.8",
        f"frame_rate: {max(1, int(round(effective_fps)))}",
        "fuse_score: True",
    ]
    path.write_text("\n".join(lines) + "\n")
    return path


# ── YOLO + ByteTrack ──────────────────────────────────────────────────────────

def load_yolo(ckpt_path):
    from ultralytics import YOLO
    model = YOLO(str(ckpt_path))
    print(f"[yolo]  {ckpt_path.name}  classes={model.names}")
    return model


def run_yolo_track(model, crop_bgr, tracker_cfg, low_conf=0.10):
    """
    Run YOLO + ByteTrack on a single crop frame.
    Returns list of (alliance, x1, y1, x2, y2, conf, track_id).
    track_id is the ByteTrack-assigned integer ID; None if unassigned.
    Pass low_conf so ByteTrack sees both high- and low-confidence detections
    for its two-pass association — it filters internally via track_high/low_thresh.
    """
    results = model.track(crop_bgr, conf=low_conf, persist=True,
                          tracker=str(tracker_cfg), verbose=False)[0]
    boxes = []
    if results.boxes is None:
        return boxes

    ids = results.boxes.id   # tensor or None
    for i in range(len(results.boxes)):
        cls_id   = int(results.boxes.cls[i])
        alliance = ALLIANCE_NAMES.get(cls_id)
        if alliance is None:
            continue
        conf = float(results.boxes.conf[i])
        x1, y1, x2, y2 = results.boxes.xyxy[i].tolist()
        tid = int(ids[i].item()) if ids is not None else None
        boxes.append((alliance, x1, y1, x2, y2, conf, tid))
    return boxes


# ── HRNet ─────────────────────────────────────────────────────────────────────

def load_hrnet(ckpt_path):
    ck  = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
    cfg = ck["cfg"]
    hm  = cfg["heatmap"]
    net = HeatmapNet(cfg["train"]["backbone"],
                     len(HRNET_CLASSES),
                     hm["output_stride"]).to(DEVICE)
    net.load_state_dict(ck["model"])
    net.eval()
    print(f"[hrnet] {ckpt_path.name}  epoch={ck.get('epoch')}  "
          f"backbone={cfg['train']['backbone']}")
    return net, hm


@torch.no_grad()
def run_hrnet(model, hm, crop_bgr):
    """Returns list of (x_crop_px, y_crop_px, alliance_str, conf)."""
    H0, W0   = crop_bgr.shape[:2]
    in_h, in_w = hm["input_size"]
    rgb   = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    rgb_r = cv2.resize(rgb, (in_w, in_h))
    t = torch.from_numpy(rgb_r).permute(2, 0, 1).float().to(DEVICE) / 255.0
    t = (t - torch.tensor([0.485, 0.456, 0.406], device=DEVICE).view(3, 1, 1)) \
        / torch.tensor([0.229, 0.224, 0.225], device=DEVICE).view(3, 1, 1)
    logits = model(t.unsqueeze(0))
    raw    = decode_peaks(logits,
                          hm["peak_threshold"],
                          hm["nms_kernel"],
                          hm["max_instances"])[0]
    sx, sy = W0 / in_w, H0 / in_h
    return [(x_hm * hm["output_stride"] * sx,
             y_hm * hm["output_stride"] * sy,
             HRNET_CLASSES[c],
             float(score))
            for x_hm, y_hm, c, score in raw]


# ── fusion ────────────────────────────────────────────────────────────────────

def attach_hrnet_to_boxes(yolo_boxes, hrnet_peaks):
    """
    For each YOLO box, find the highest-confidence HRNet peak of the same
    alliance that falls inside the box.  Each peak is claimed by at most one
    box (greedy, highest hrnet_conf first).

    Input:  yolo_boxes = [(alliance, x1,y1,x2,y2, bbox_conf, track_id), ...]
    Output: [(alliance, x1,y1,x2,y2, bbox_conf, track_id, hx, hy, hrnet_conf), ...]
              hx/hy/hrnet_conf are None when no peak was attached.
    """
    peaks = list(hrnet_peaks)
    peak_to_boxes = [[] for _ in peaks]
    for pi, (hx, hy, ha, _) in enumerate(peaks):
        for bi, (ba, x1, y1, x2, y2, _, _tid) in enumerate(yolo_boxes):
            if ha != ba:
                continue
            if x1 <= hx <= x2 and y1 <= hy <= y2:
                cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
                peak_to_boxes[pi].append((np.hypot(hx - cx, hy - cy), bi))

    box_best: dict[int, tuple] = {}
    for pi, (hx, hy, ha, hconf) in sorted(
            enumerate(peaks), key=lambda x: -x[1][3]):
        if not peak_to_boxes[pi]:
            continue
        _, bi = min(peak_to_boxes[pi])
        if bi not in box_best or hconf > box_best[bi][0]:
            box_best[bi] = (hconf, pi)

    result = []
    for bi, (ba, x1, y1, x2, y2, bconf, tid) in enumerate(yolo_boxes):
        if bi in box_best:
            hconf, pi = box_best[bi]
            hx, hy, _, _ = peaks[pi]
            result.append((ba, x1, y1, x2, y2, bconf, tid, hx, hy, hconf))
        else:
            result.append((ba, x1, y1, x2, y2, bconf, tid, None, None, None))

    return result


def boxes_to_field(fused, K, dist, R, tvec, cx0, cy0):
    """
    Convert fused detections to field coordinates.
    Input:  fused from attach_hrnet_to_boxes (10-tuples)
    Output: {"blue": [...dicts...], "red": [...dicts...]}
    """
    out = {"blue": [], "red": []}
    if not fused:
        return out

    pts_crop = []
    sources  = []
    for ba, x1, y1, x2, y2, bconf, tid, hx, hy, hconf in fused:
        if hx is not None:
            pts_crop.append([hx, hy])
            sources.append(("hrnet", ba, x1, y1, x2, y2, bconf, tid, hconf))
        else:
            gx = (x1 + x2) / 2
            gy = max(y1, y2 - GROUND_OFFSET_PX)
            pts_crop.append([gx, gy])
            sources.append(("bbox", ba, x1, y1, x2, y2, bconf, tid, None))

    pts_np = np.array(pts_crop, dtype=np.float64)
    field  = pixels_to_field(pts_np, K, dist, R, tvec, cx0, cy0)

    for i, (src, ba, x1, y1, x2, y2, bconf, tid, hconf) in enumerate(sources):
        fx, fy = field[i]
        if np.isnan(fx) or np.isnan(fy):
            continue
        det = {
            "track_id":     tid,
            "bbox":         [round(x1), round(y1), round(x2), round(y2)],
            "bbox_conf":    round(bconf, 4),
            "x":            round(float(fx), 4),
            "y":            round(float(fy), 4),
            "field_source": src,
            "conf":         round(bconf, 4),
        }
        if hconf is not None:
            det["hrnet_conf"] = round(hconf, 4)
        out[ba].append(det)

    return out


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--match",      default="match2")
    ap.add_argument("--video",      default=None)
    ap.add_argument("--yolo-ckpt",  default=None)
    ap.add_argument("--hrnet-ckpt", default=None)
    ap.add_argument("--stride",     type=int,   default=3)
    ap.add_argument("--view",       default="main")
    ap.add_argument("--out",        default=None)
    ap.add_argument("--yolo-conf",  type=float, default=0.25,
                    help="high-confidence threshold (ByteTrack track_high_thresh)")
    ap.add_argument("--yolo-low-conf", type=float, default=0.10,
                    help="low-confidence threshold passed to YOLO and ByteTrack "
                         "track_low_thresh; enables two-pass association rescue")
    ap.add_argument("--no-hrnet",   action="store_true",
                    help="skip HRNet; use bbox ground-contact for all positions")
    ap.add_argument("--track-buffer", type=int, default=80,
                    help="ByteTrack frames-to-keep-lost-track-alive "
                         "(default 80 ~= 4s at ~20fps effective)")
    args = ap.parse_args()

    match      = args.match
    video      = pathlib.Path(args.video) if args.video else PROJECT / f"{match}.mp4"
    yolo_ckpt  = pathlib.Path(args.yolo_ckpt)  if args.yolo_ckpt  else YOLO_CKPT_DEFAULT
    hrnet_ckpt = pathlib.Path(args.hrnet_ckpt) if args.hrnet_ckpt else HRNET_CKPT_DEFAULT

    out_dir   = ROOT / "data"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path  = pathlib.Path(args.out) if args.out \
                else out_dir / f"{match}_detections.jsonl"
    trk_path  = out_path.parent / f"{match}_tracks.jsonl"

    # Camera
    K, dist, R, tvec = load_camera(match, args.view)
    cam_world = (-R.T @ tvec).round(3)
    print(f"[camera] centre={cam_world} m  view={args.view}")

    # Crop
    profile = json.loads((PROJECT / "homography" / "data" / "profiles" /
                           f"{match}_layout.json").read_text())
    view_meta = next((v for v in profile["views"] if v["name"] == args.view), None)
    if view_meta is None and args.view == "main":
        # 00_split_views.py names views view0/view1/... by detection order, not
        # size (match8 has view1 > view0), so it doesn't always match the semantic
        # "main"/"bot_left"/"bot_right" names used by the pose/intrinsics files.
        # The main broadcast camera is always the dominant crop, so fall back to
        # the largest-fraction view when the semantic name isn't present.
        view_meta = max(profile["views"], key=lambda v: v.get("fraction", 0))
        print(f"[layout] no view named 'main' in profile -- using largest view "
              f"'{view_meta['name']}' (fraction={view_meta.get('fraction')})")
    cx0, cy0, cx1, cy1 = view_meta["box"]
    print(f"[layout] {args.view} crop: ({cx0},{cy0})-({cx1},{cy1})")

    # Video — read fps/frame-count before creating ByteTrack config
    cap      = cv2.VideoCapture(str(video))
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps      = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n_proc   = n_frames // args.stride
    eff_fps  = fps / args.stride
    print(f"[video] {n_frames} frames @ {fps:.1f}fps  stride={args.stride}"
          f"  -> ~{n_proc} frames to process  (effective {eff_fps:.1f}fps)")
    print(f"[out]   {out_path}")

    # ByteTrack config (written per-run so frame_rate is always correct)
    tracker_cfg = make_bytetrack_cfg(ROOT, eff_fps,
                                     high_thresh=args.yolo_conf,
                                     low_thresh=args.yolo_low_conf,
                                     track_buffer=args.track_buffer)

    # Models
    yolo_model = load_yolo(yolo_ckpt)
    if not args.no_hrnet:
        hrnet_model, hm_cfg = load_hrnet(hrnet_ckpt)
    else:
        hrnet_model = hm_cfg = None
        print("[hrnet] disabled — using bbox ground-contact only")

    t0 = time.time()
    processed = 0
    counts = {"blue": 0, "red": 0, "hrnet_attached": 0}

    with open(out_path, "w") as fdet, open(trk_path, "w") as ftrk:
        for frame_idx in range(0, n_frames, args.stride):
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ok, frame = cap.read()
            if not ok:
                break

            crop = frame[cy0:cy1, cx0:cx1]

            # YOLO + ByteTrack
            yolo_boxes = run_yolo_track(yolo_model, crop, tracker_cfg,
                                        low_conf=args.yolo_low_conf)

            # HRNet (only when YOLO found something)
            hrnet_peaks = []
            if hrnet_model is not None and yolo_boxes:
                hrnet_peaks = run_hrnet(hrnet_model, hm_cfg, crop)

            # Fuse
            fused  = attach_hrnet_to_boxes(yolo_boxes, hrnet_peaks)
            by_cls = boxes_to_field(fused, K, dist, R, tvec, cx0, cy0)

            counts["blue"] += len(by_cls["blue"])
            counts["red"]  += len(by_cls["red"])
            counts["hrnet_attached"] += sum(
                1 for d in by_cls["blue"] + by_cls["red"]
                if d.get("field_source") == "hrnet")

            t_sec = round(frame_idx / fps, 3)

            # Detections JSONL
            fdet.write(json.dumps({
                "frame": frame_idx,
                "t":     t_sec,
                "blue":  by_cls["blue"],
                "red":   by_cls["red"],
                "yolo_raw": [
                    {"alliance": a, "track_id": tid,
                     "bbox": [round(x1), round(y1), round(x2), round(y2)],
                     "conf": round(c, 4)}
                    for a, x1, y1, x2, y2, c, tid in yolo_boxes
                ],
                "hrnet_raw": [
                    {"alliance": a,
                     "x_crop": round(float(hx), 2),
                     "y_crop": round(float(hy), 2),
                     "conf":   round(float(hc), 4)}
                    for hx, hy, a, hc in hrnet_peaks
                ],
            }) + "\n")

            # Tracks JSONL — active ByteTrack IDs this frame (no EMA smoothing,
            # ByteTrack's Kalman filter handles motion prediction internally)
            track_recs = [
                {"track_id": d["track_id"], "alliance": a,
                 "x": d["x"], "y": d["y"], "conf": d["conf"]}
                for a in ("blue", "red")
                for d in by_cls[a]
                if d.get("track_id") is not None
            ]
            ftrk.write(json.dumps({
                "frame":  frame_idx,
                "t":      t_sec,
                "tracks": track_recs,
            }) + "\n")

            processed += 1

            if processed % 300 == 0:
                elapsed = time.time() - t0
                rate    = processed / elapsed if elapsed > 0 else 0
                eta     = (n_proc - processed) / rate if rate > 0 else 0
                hrnet_pct = (counts["hrnet_attached"] /
                             max(1, counts["blue"] + counts["red"]) * 100)
                print(f"  {processed}/{n_proc}  {rate:.1f} f/s  eta {eta:.0f}s"
                      f"  hrnet_attached={hrnet_pct:.0f}%")

    cap.release()
    elapsed = time.time() - t0
    print(f"\n[done] {processed} frames in {elapsed:.1f}s "
          f"({elapsed/max(1,processed)*1000:.1f}ms/frame)")
    hrnet_pct = (counts["hrnet_attached"] /
                 max(1, counts["blue"] + counts["red"]) * 100)
    print(f"  detections: blue={counts['blue']}  red={counts['red']}"
          f"  hrnet_attached={hrnet_pct:.0f}%")
    print(f"  detections: {out_path}")
    print(f"  tracks:     {trk_path}")


if __name__ == "__main__":
    main()
