"""YOLO robot boxes as spotter dots, alone or fused with the HRNet spotter.

Both spotters return the same thing, [(x, y, alliance, score)] in frame pixels, so the
tracker cannot tell them apart:

    hrnet   spotter.RobotSpotter: a heatmap peak at each robot's centre (what ran so far)
    yolo    YoloSpotter: the centre of each box from yolo/ (2 classes: blue, red)
    fused   FusedSpotter: both, cross-checked. Why two models: they fail differently.
            HRNet places a precise centre but drops robots it is unsure of (one pressed
            against the hub, half hidden); YOLO sees the whole robot's outline but its
            box centre wobbles with the box edges. So:
              - a dot inside a box is one robot: HRNet's position, and the two scores
                combined (noisy-OR), so two weak "maybe"s make a "yes"
              - a box with no dot is kept if YOLO is sure on its own (YOLO_ALONE):
                the robots HRNet misses
              - a dot with no box is kept if HRNet is sure on its own (the usual
                threshold): YOLO's misses
            Alliance: the more confident of the two.

It lives in yolo/run so other modules use YOLO through `yolo.run`, as they use HRNet
through `hrnet.run`.

    .venv\\Scripts\\python -m mtmct.run.track_robots --spotter fused 2026mabil_qm46
    .venv\\Scripts\\python -m hrnet.debug.eval_spotter --yolo yolo\\data\\runs\\robot_detection\\weights\\best.pt
"""

from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from hrnet.run.spotter import RobotSpotter, decode

YOLO_CKPT = Path(__file__).resolve().parents[1] / "data" / "runs" / "robot_detection" / "weights" / "best.pt"
YOLO_CLASSES = ("blue", "red")  # yolo/config.yaml classes, in class-id order
YOLO_IMGSZ = 1280               # yolo/config.yaml train.imgsz
YOLO_THRESHOLD = 0.25           # yolo alone: ultralytics' default
YOLO_ALONE = 0.5                # fused: a box with no HRNet dot needs this much confidence
HRNET_FLOOR = 0.15              # fused: weakest HRNet peak a box can confirm
BOX_MARGIN = 0.1                # fused: a dot this far (fraction of box size) outside a box still pairs


class YoloSpotter:
    def __init__(self, ckpt: Path = YOLO_CKPT, device: str = "cuda", threshold: float = YOLO_THRESHOLD):
        from ultralytics import YOLO  # only needed when YOLO is used
        if not Path(ckpt).exists():
            raise FileNotFoundError(f"YOLO weights not found: {ckpt} (train with yolo/train/train.py)")
        self.model = YOLO(str(ckpt))
        names = [self.model.names[i] for i in sorted(self.model.names)]
        if len(names) != len(YOLO_CLASSES):
            raise ValueError(f"{ckpt} has classes {names}; need the 2-class (blue, red) model, "
                             f"not the 1-class robot one")
        self.device, self.threshold = device, threshold

    def boxes(self, frame_bgr, threshold=None):
        """[(x1, y1, x2, y2, alliance, conf)] in frame pixels. agnostic_nms: one box per robot
        even when both classes fire on it (what the old 03_predict.py's dedup_boxes did afterwards)."""
        r = self.model(frame_bgr, conf=self.threshold if threshold is None else threshold,
                       imgsz=YOLO_IMGSZ, device=self.device, agnostic_nms=True, verbose=False)[0]
        xyxy = r.boxes.xyxy.cpu().numpy()
        conf = r.boxes.conf.cpu().numpy()
        cls = r.boxes.cls.cpu().numpy().astype(int)
        return [(*map(float, b), YOLO_CLASSES[c], float(p)) for b, c, p in zip(xyxy, cls, conf)]

    def __call__(self, frame_bgr):
        return box_dots(self.boxes(frame_bgr))


def box_dots(boxes):
    return [((x1 + x2) / 2, (y1 + y2) / 2, a, p) for x1, y1, x2, y2, a, p in boxes]


def fuse(dots, boxes, threshold, alone=YOLO_ALONE, margin=BOX_MARGIN):
    """HRNet dots [(x, y, alliance, score)] + YOLO boxes [(x1, y1, x2, y2, alliance, conf)]
    -> [(x, y, alliance, score)]. threshold: what an HRNet dot needs on its own."""
    cost = np.full((len(dots), len(boxes)), np.inf)
    for i, (x, y, _, _) in enumerate(dots):
        for j, (x1, y1, x2, y2, _, _) in enumerate(boxes):
            mx, my = margin * (x2 - x1), margin * (y2 - y1)
            if x1 - mx <= x <= x2 + mx and y1 - my <= y <= y2 + my:
                # Prefer the dot nearest the box centre, relative to the box's size.
                cost[i, j] = np.hypot((x - (x1 + x2) / 2) / (x2 - x1 + 1e-6),
                                      (y - (y1 + y2) / 2) / (y2 - y1 + 1e-6))
    pairs = []
    if np.isfinite(cost).any():
        rows, cols = linear_sum_assignment(np.where(np.isfinite(cost), cost, 1e6))
        pairs = [(i, j) for i, j in zip(rows, cols) if np.isfinite(cost[i, j])]

    out, used_dots, used_boxes = [], set(), set()
    for i, j in pairs:
        x, y, a_h, p_h = dots[i]
        a_y, p_y = boxes[j][4], boxes[j][5]
        p = 1 - (1 - p_h) * (1 - p_y)
        if p >= threshold:
            out.append((x, y, a_h if p_h >= p_y else a_y, p))
            used_dots.add(i)
            used_boxes.add(j)
    out += [d for i, d in enumerate(dots) if i not in used_dots and d[3] >= threshold]
    out += [d for j, d in enumerate(box_dots(boxes)) if j not in used_boxes and d[3] >= alone]
    return out


class FusedSpotter:
    def __init__(self, hrnet: RobotSpotter = None, yolo: YoloSpotter = None, device: str = "cuda"):
        self.hrnet = hrnet or RobotSpotter(device=device)
        self.yolo = yolo or YoloSpotter(device=device)

    def hrnet_dots(self, frame_bgr, floor=HRNET_FLOOR):
        """HRNet dots down to `floor`, so a box can confirm a weak one."""
        prob, flipped = self.hrnet.heatmaps(frame_bgr)
        if flipped is not None:
            prob = (prob + flipped) / 2
        hm = self.hrnet.hm
        return self.hrnet.to_frame(decode(prob, floor, hm["nms_kernel"], hm["max_instances"]), frame_bgr.shape)

    def __call__(self, frame_bgr):
        boxes = self.yolo.boxes(frame_bgr, threshold=min(HRNET_FLOOR, YOLO_ALONE))
        return fuse(self.hrnet_dots(frame_bgr), boxes, self.hrnet.hm["peak_threshold"])


def make_spotter(kind: str, device: str = "cuda"):
    """--spotter hrnet | yolo | fused"""
    if kind == "hrnet":
        return RobotSpotter(device=device)
    if kind == "yolo":
        return YoloSpotter(device=device)
    if kind == "fused":
        return FusedSpotter(device=device)
    raise ValueError(f"unknown spotter {kind!r}: hrnet, yolo or fused")
