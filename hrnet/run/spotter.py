"""Robot spotter: the trained HRNet keypoint model run on one frame.

Gives one dot per robot, on the carpet under the bumper centre, labelled blue or red.
It lives in hrnet/run (it started in ocr/) so other modules call hrnet's inference
through `hrnet.run` instead of loading hrnet/model.py by file path.
See hrnet/README.md for how the model was trained.
"""

from pathlib import Path

import cv2
import timm
import torch
import torch.nn.functional as F

from hrnet.run import model as hr

# Peak threshold for the spotter; None = the checkpoint's saved heatmap.peak_threshold.
# Tune it with hrnet/debug/eval_spotter.py: flip averaging smooths peaks, so its best value can differ.
PEAK_THRESHOLD = None
CROSS_NMS = 2  # heatmap px: a weaker peak of the other alliance this close is the same robot


def flip_back(hm, in_w, stride):
    """Un-mirror the heatmap of a horizontally flipped input.

    Input pixel x maps to x' = in_w-1-x; on the stride-s heatmap that is a mirror about
    (in_w-1)/s/2, not about the heatmap's own centre (w-1)/2. Flipping the heatmap back
    leaves every peak (in_w-1)/s - (w-1) px to the left (0.75 for 768/4); shift it right
    by that much, linearly interpolated.
    """
    hm = hm.flip(-1)
    shift = (in_w - 1) / stride - (hm.shape[-1] - 1)
    whole, frac = int(shift // 1), shift % 1
    edge = hm[..., :1].expand(*hm.shape[:-1], whole + 1)   # repeat the left column
    padded = torch.cat([edge, hm], -1)[..., :hm.shape[-1] + 1]
    return (1 - frac) * padded[..., 1:] + frac * padded[..., :-1]


def _offset(m, p, n) -> float:
    """Vertex of the parabola through (-1, m), (0, p), (1, n), clamped to half a pixel."""
    m, p, n = float(m), float(p), float(n)
    denom = m - 2 * p + n
    return 0.0 if denom >= 0 else max(-0.5, min(0.5, 0.5 * (m - n) / denom))


def decode(prob, threshold, nms_kernel, max_instances):
    """Peaks of one image's [C, h, w] probability heatmap: [(x, y, channel, score)] in
    heatmap px, with three changes from hrnet/model.py's decode_peaks:

    - Sub-pixel position: the log of a Gaussian peak is a parabola, so a parabola through
      a peak's log-probability and its two neighbours (per axis) recovers the centre
      between pixels. One heatmap px is 10 frame px across a 1920-wide frame; integer
      peaks were off by up to 5.
    - Cross-alliance NMS: a blue and a red peak on one robot (bumper colour unclear) made
      two dots, and the spurious one could claim the robot's bumper text, which attaches
      to the nearest dot. Only the stronger of two peaks within CROSS_NMS px is kept.
    - A peak centred between two pixels gives two equal local maxima; only one is kept.
    - Ranked by score before max_instances is applied, as before.
    """
    C, h, w = prob.shape
    pad = nms_kernel // 2
    keep = (F.max_pool2d(prob[None], nms_kernel, stride=1, padding=pad)[0] == prob) & (prob >= threshold)
    peaks = sorted(((float(prob[c, y, x]), int(x), int(y), int(c))
                    for c, y, x in torch.nonzero(keep).tolist()), reverse=True)
    logp = prob.clamp_min(1e-6).log()
    out = []
    for score, x, y, c in peaks:
        if any(abs(x - x2) <= (pad if c2 == c else CROSS_NMS) and abs(y - y2) <= (pad if c2 == c else CROSS_NMS)
               for _, x2, y2, c2, _ in out):
            continue  # same robot: the other alliance's weaker peak, or a tie on a flat top
        dx = _offset(logp[c, y, x - 1], logp[c, y, x], logp[c, y, x + 1]) if 0 < x < w - 1 else 0.0
        dy = _offset(logp[c, y - 1, x], logp[c, y, x], logp[c, y + 1, x]) if 0 < y < h - 1 else 0.0
        out.append((score, x, y, c, (x + dx, y + dy)))
        if len(out) == max_instances:
            break
    return [(fx, fy, c, score) for score, _, _, c, (fx, fy) in out]




DEFAULT_CKPT = Path(__file__).resolve().parent.parent / "data" / "checkpoints" / "best.pt"


class RobotSpotter:
    def __init__(self, ckpt: Path = DEFAULT_CKPT, device: str = "cuda", flip_tta: bool = True):
        ck = torch.load(ckpt, map_location=device, weights_only=False)  # the repo's own checkpoint
        cfg = ck["cfg"]  # trust the checkpoint's saved config over hrnet/config.yaml (they can drift)
        self.hm = dict(cfg["heatmap"])
        if PEAK_THRESHOLD is not None:
            self.hm["peak_threshold"] = PEAK_THRESHOLD
        self.classes = list(hr.CLASSES)
        # Flip test-time augmentation: also run the mirrored frame and average the two
        # heatmaps. The model was trained with random horizontal flips, so both views are
        # in-distribution; averaging cuts single-frame misses and stray peaks -- and every
        # missed frame can break a track. Doubles the spotter's (small) share of run time.
        self.flip_tta = flip_tta

        # HeatmapNet asks timm for ImageNet-pretrained weights (an ~80 MB download) that
        # load_state_dict overwrites immediately, so build it without them.
        create = timm.create_model
        timm.create_model = lambda *a, **kw: create(*a, **{**kw, "pretrained": False})
        try:
            net = hr.HeatmapNet(cfg["train"]["backbone"], len(self.classes), self.hm["output_stride"])
        finally:
            timm.create_model = create
        net.load_state_dict(ck["model"])
        self.net = net.to(device).eval()

        self.device = device
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device).view(3, 1, 1)
        # Leave cudnn.benchmark off: it re-tunes kernels for every new input shape, and the
        # OCR models running alongside see many shapes (one first frame took ~2 min with it on).
        torch.backends.cudnn.benchmark = False

    @torch.no_grad()
    def heatmaps(self, frame_bgr):
        """(plain, flipped-back) [C, h, w] probability heatmaps on the CPU; flipped-back is
        None without flip TTA. Split out so eval_spotter.py can decode them many ways."""
        ih, iw = self.hm["input_size"]
        rgb = cv2.cvtColor(cv2.resize(frame_bgr, (iw, ih)), cv2.COLOR_BGR2RGB)
        x = torch.from_numpy(rgb).to(self.device).permute(2, 0, 1).float() / 255.0
        x = (x - self.mean) / self.std
        prob = torch.sigmoid(self.net(x[None]))[0].float().cpu()
        if not self.flip_tta:
            return prob, None
        flipped = torch.sigmoid(self.net(x.flip(-1)[None]))[0].float().cpu()
        return prob, flip_back(flipped, iw, self.hm["output_stride"])

    def to_frame(self, dets, frame_shape):
        """Heatmap-px detections -> [(x, y, alliance, score)] in frame pixels."""
        H, W = frame_shape[:2]
        ih, iw = self.hm["input_size"]
        s = self.hm["output_stride"]
        return [(xh * s * W / iw, yh * s * H / ih, self.classes[c], p) for xh, yh, c, p in dets]

    def __call__(self, frame_bgr) -> list[tuple[float, float, str, float]]:
        """Robots in one frame as [(x, y, alliance, score)] in frame pixels."""
        prob, flipped = self.heatmaps(frame_bgr)
        if flipped is not None:
            prob = (prob + flipped) / 2
        dets = decode(prob, self.hm["peak_threshold"], self.hm["nms_kernel"], self.hm["max_instances"])
        return self.to_frame(dets, frame_bgr.shape)
