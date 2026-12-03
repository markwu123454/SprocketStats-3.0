"""Measure the robot spotter on labelled frames: old decoding vs the new one, and the best threshold.

Uses the HRNet trainer's own validation split (hrnet/train/train.py match_split, same
seed and val_frac), so the frames were never trained on. Needs the labelled images locally
(hrnet/data/images, as mirrored by hrnet/train/pull_dataset.py).

    .venv\\Scripts\\python -m hrnet.debug.eval_spotter                  # held-out matches
    .venv\\Scripts\\python -m hrnet.debug.eval_spotter --season 2026    # only 2026 frames
    .venv\\Scripts\\python -m hrnet.debug.eval_spotter --all            # every frame (optimistic: incl. training)
    .venv\\Scripts\\python -m hrnet.debug.eval_spotter --all --audit    # list labels the model strongly disputes
    .venv\\Scripts\\python -m hrnet.debug.eval_spotter --yolo yolo\\data\\runs\\robot_detection\\weights\\best.pt

Variants:
  old        hrnet/run/model.py decode_peaks: integer peaks, alliances decoded independently
  new        hrnet/run/spotter.py decode: sub-pixel peaks, one dot per robot across alliances
  new+flip   the same on the average of the frame's and its mirror's heatmaps (what runs now)
  yolo       (with --yolo) box centres of the 2-class YOLO model; thresh = box confidence
  fused      (with --yolo) yolo/run/spotter.py fuse of new+flip and YOLO; thresh = what an HRNet dot
             needs alone (a YOLO box alone needs YOLO_ALONE)
  Caveat: YOLO has its own split (yolo/config.yaml, its own Label Studio project), so its
  "held-out" frames may include ones it trained on. Compare on frames neither trained on
  (e.g. the newest matches), or treat yolo/fused as optimistic.

A detection is correct if it is the same alliance and within --tol of the image diagonal
(2%, as in training) of a labelled robot, matched one-to-one. Detections on robots labelled
"unknown"/"climbing" are ignored, as training ignores them. Columns: P/R/F1 per alliance,
aF1 ignoring alliance, err = mean px distance of correct detections, dbl = dots of both
alliances on one robot (each one spurious).
"""

import argparse
import json
import math
import sys
from pathlib import Path, PureWindowsPath

import cv2
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from hrnet.run import model as hr
from hrnet.run.spotter import RobotSpotter, decode

HRNET = Path(__file__).resolve().parents[1]
THRESHOLDS = [0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.6]
SURE, UNSURE = 0.6, 0.15  # audit: model confident / model sees (almost) nothing


def load_split():
    """hrnet/train/train.py, imported only for its match_split (it imports training deps)."""
    from hrnet.train import train
    return train


def local_image(raw, root):
    """Manifest paths are absolute on the labelling machine (and predate the HRNet-W32 ->
    hrnet rename): keep the part after .../frc/images/ or .../data/images/ and re-root it."""
    parts = PureWindowsPath(raw).parts if "\\" in raw else raw.split("/")
    lower = [p.lower() for p in parts]
    for i in range(len(parts) - 1, 0, -1):
        if lower[i] == "images" and lower[i - 1] in ("frc", "data"):
            return root.joinpath(*parts[i + 1:])
    return root / parts[-1]


def match(dets, gts, ignore, tol):
    """dets/gts: [(x, y, ch)]. Returns (tp, fp, fn, matched distances)."""
    tp = fp = fn = 0
    dists = []
    for c in {d[2] for d in dets} | {g[2] for g in gts}:
        P = [d for d in dets if d[2] == c]
        G = [g for g in gts if g[2] == c]
        if P and G:
            cost = np.array([[math.hypot(g[0] - p[0], g[1] - p[1]) for p in P] for g in G])
            ri, ci = linear_sum_assignment(cost)
            hit = [(i, j) for i, j in zip(ri, ci) if cost[i, j] <= tol]
            used = {j for _, j in hit}
            dists += [cost[i, j] for i, j in hit]
            tp += len(hit)
            fn += len(G) - len(hit)
        else:
            used = set()
            fn += len(G)
        # Unmatched detections on an "unknown"/"climbing" robot are neither right nor wrong.
        fp += sum(1 for j, p in enumerate(P) if j not in used
                  and not any(math.hypot(p[0] - u[0], p[1] - u[1]) <= tol for u in ignore))
    return tp, fp, fn, dists


def audit(frame_path, rec, prob, W, H, spotter, tol):
    """Labels the model strongly disputes, as printable lines.

    swapped?   labelled one alliance, the model is sure it's the other (and not this one)
    missing?   the model is sure of a robot no label is near
    In a sample of 8 labelled frames, 2024lake_qm22 frame_000020 had all six main-view
    robots' alliances swapped -- the model was right, and the label taught it the opposite.
    """
    s, (ih, iw) = spotter.hm["output_stride"], spotter.hm["input_size"]
    ch_of = {c: i for i, c in enumerate(spotter.classes)}
    out = []

    def peak(c, x, y):
        hx, hy = int(x * iw / W / s), int(y * ih / H / s)
        return float(prob[c, max(0, hy - 2):hy + 3, max(0, hx - 2):hx + 3].max())

    for q in rec["points"]:
        c = ch_of.get(q["cls"])
        if c is None:
            continue
        own, other = peak(c, q["x_px"], q["y_px"]), peak(1 - c, q["x_px"], q["y_px"])
        if other >= SURE and own <= UNSURE:
            out.append(f"swapped?  labelled {q['cls']:<4} at ({q['x_px']:.0f},{q['y_px']:.0f}): "
                       f"model {spotter.classes[1 - c]} {other:.2f}, {q['cls']} {own:.2f}")
    labelled = [(q["x_px"], q["y_px"]) for q in rec["points"]]
    for x, y, c, score in decode(prob, SURE, spotter.hm["nms_kernel"], spotter.hm["max_instances"]):
        fx, fy = x * s * W / iw, y * s * H / ih
        if not any(math.hypot(fx - lx, fy - ly) <= tol for lx, ly in labelled):
            out.append(f"missing?  model {spotter.classes[c]} {score:.2f} at ({fx:.0f},{fy:.0f}), no label near")
    return [f"{rec.get('match', '?')} {frame_path.name}: {line}" for line in out]


def prf(tp, fp, fn):
    p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return p, r, 2 * p * r / max(p + r, 1e-9)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--manifest", default=str(HRNET / "data" / "exports" / "manifest.jsonl"))
    ap.add_argument("--images", default=str(HRNET / "data" / "images"))
    ap.add_argument("--season", type=int, default=None)
    ap.add_argument("--all", action="store_true", help="every frame, not just the held-out matches")
    ap.add_argument("--tol", type=float, default=0.02, help="match radius, fraction of image diagonal")
    ap.add_argument("--audit", action="store_true",
                    help="also list labels the model strongly disputes (swapped alliance, missed robot)")
    ap.add_argument("--yolo", metavar="CKPT", help="also score the 2-class YOLO model, alone and fused")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    root = Path(args.images)
    records = [json.loads(line) for line in open(args.manifest)]
    if not args.all:
        tr = load_split()
        _, records = tr.match_split(records, val_frac=tr.T.get("val_frac", 0.15), seed=tr.T["seed"])
    if args.season:
        records = [r for r in records if r.get("season") == args.season]
    frames = []
    for r in records:
        path = local_image(r["image"], root)
        if path.exists():
            frames.append((r, path))
    missing = len(records) - len(frames)
    if not frames:
        sys.exit(f"None of {len(records)} frames found under {root}. Pull the images first "
                 f"(hrnet/train/pull_dataset.py) or pass --images.")
    print(f"{len(frames)} frames" + (f" ({missing} missing locally, skipped)" if missing else "")
          + (" -- ALL frames, includes training data" if args.all else " from held-out matches"))

    spotter = RobotSpotter(device=args.device, flip_tta=True)
    hm = spotter.hm
    s, (ih, iw) = hm["output_stride"], hm["input_size"]
    ch_of = {c: i for i, c in enumerate(spotter.classes)}

    variants = ("old", "new", "new+flip")
    yolo = None
    if args.yolo:
        from yolo.run.spotter import YoloSpotter, box_dots, fuse
        yolo = YoloSpotter(args.yolo, device=args.device)
        variants += ("yolo", "fused")
    tally = {(v, t): [0, 0, 0, [], 0, 0, 0, 0] for v in variants for t in THRESHOLDS}
    disputes = []
    for r, path in frames:
        img = cv2.imread(str(path))
        H, W = img.shape[:2]
        tol = args.tol * math.hypot(W, H)
        gts = [(p["x_px"], p["y_px"], ch_of[p["cls"]]) for p in r["points"] if p["cls"] in ch_of]
        ignore = [(p["x_px"], p["y_px"]) for p in r["points"] if p["cls"] not in ch_of]
        plain, flipped = spotter.heatmaps(img)
        averaged = (plain + flipped) / 2
        if args.audit:
            disputes += audit(path, r, averaged, W, H, spotter, tol)
        if yolo:
            boxes = yolo.boxes(img, threshold=min(THRESHOLDS))
            floor = spotter.to_frame(decode(averaged, min(THRESHOLDS), hm["nms_kernel"], hm["max_instances"]),
                                     img.shape)
        for t in THRESHOLDS:
            for v in variants:
                if v in ("yolo", "fused"):
                    found = (box_dots([b for b in boxes if b[5] >= t]) if v == "yolo"
                             else fuse(floor, boxes, t))
                    raw = [(x * iw / W / s, y * ih / H / s, ch_of[a], p) for x, y, a, p in found]
                elif v == "old":
                    logits = torch.logit(plain[None].clamp(1e-6, 1 - 1e-6))
                    raw = hr.decode_peaks(logits, t, hm["nms_kernel"], hm["max_instances"])[0]
                else:
                    raw = decode(plain if v == "new" else averaged, t, hm["nms_kernel"], hm["max_instances"])
                dets = [(x * s * W / iw, y * s * H / ih, c) for x, y, c, _ in raw]
                tp, fp, fn, d = match(dets, gts, ignore, tol)
                atp, afp, afn, _ = match([(x, y, 0) for x, y, _ in dets], [(x, y, 0) for x, y, _ in gts],
                                         ignore, tol)
                dbl = sum(1 for i, a in enumerate(dets) for b in dets[i + 1:]
                          if a[2] != b[2] and math.hypot(a[0] - b[0], a[1] - b[1]) < tol)
                acc = tally[(v, t)]
                acc[0] += tp; acc[1] += fp; acc[2] += fn; acc[3] += d
                acc[4] += atp; acc[5] += afp; acc[6] += afn; acc[7] += dbl

    cfg_t = hm["peak_threshold"]
    print(f"\n{'variant':<9} {'thresh':>6} {'P':>6} {'R':>6} {'F1':>6} {'aF1':>6} {'err px':>7} {'dbl':>4}")
    for v in variants:
        rows = {t: tally[(v, t)] for t in THRESHOLDS}
        best = max(THRESHOLDS, key=lambda t: prf(*rows[t][:3])[2])
        for t in sorted({cfg_t, best}) if cfg_t in rows else [best]:
            tp, fp, fn, d, atp, afp, afn, dbl = rows[t]
            p, rc, f1 = prf(tp, fp, fn)
            tag = ("config" if t == cfg_t else "") + (" best" if t == best else "")
            print(f"{v:<9} {t:>6.2f} {p:6.3f} {rc:6.3f} {f1:6.3f} {prf(atp, afp, afn)[2]:6.3f} "
                  f"{(np.mean(d) if d else float('nan')):7.1f} {dbl:>4}  {tag.strip()}")
    print("\nIf new+flip's best threshold beats the config one, set PEAK_THRESHOLD in hrnet/run/spotter.py.")
    if args.audit:
        print(f"\n{len(disputes)} disputed labels (check each in Label Studio; fix the real errors, retrain):")
        for line in disputes:
            print("  " + line)


if __name__ == "__main__":
    main()
