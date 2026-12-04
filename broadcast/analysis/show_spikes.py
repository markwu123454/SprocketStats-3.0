#!/usr/bin/env python3
"""
Diagnostic: for a hand-picked list of flagged spike frames (isolated-outlier
reads found by raw_scan.py's data -- a value that differs sharply from BOTH
its temporal neighbors while those neighbors agree with each other), pull
the actual video frames and render what the classifier saw: the field crop,
the segmented glyph boxes, and each glyph resized against its best-matching
template -- prev / spike / next, side by side, upscaled for legibility.

Not a general-purpose tool -- TARGETS below is a fixed list of (match,
field, prev/spike/next frame indices) copied from a spike-detection query
run directly in chat. Purpose is purely to visually show what's happening
at each flagged frame, not to re-derive which frames are flagged.

Usage
-----
  python broadcast/analysis/show_spikes.py
"""
import importlib.util, json, pathlib

import cv2
import numpy as np

ROOT = pathlib.Path(__file__).parent.parent  # broadcast/
DATA_DIR = ROOT / "data"
OUT_DIR = pathlib.Path(__file__).parent / "spike_crops"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


calib = _load("calibrate", ROOT / "tools" / "calibrate.py")
extract = _load("extract", ROOT / "pipeline" / "03_extract.py")

_cap_cache = {}


def get_frame(match, idx):
    if match not in _cap_cache:
        _cap_cache[match] = cv2.VideoCapture(str(ROOT.parent / f"{match}.mp4"))
    cap = _cap_cache[match]
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, frame = cap.read()
    return frame if ok else None


def upscale(img, factor):
    return cv2.resize(img, None, fx=factor, fy=factor, interpolation=cv2.INTER_NEAREST)


def box_of(match_boxes, field_name):
    if "[" in field_name:
        side, idx = field_name[:-1].split("[")
        return match_boxes[side][int(idx)]["box"]
    return match_boxes[field_name]["box"]


def field_kind(field_name):
    if field_name == "clock":
        return "clock"
    if "badges" in field_name:
        return "badge"
    return "score"


def annotate_field_crop(frame, box, kind, factor=10):
    """Field crop upscaled, with segmented glyph boxes drawn + each glyph's
    best-matching template char + score labeled above it."""
    x0, y0, x1, y1 = box
    polarity = "dark" if kind == "clock" else "light"
    glyph_boxes = calib.segment_glyphs(frame, box, polarity)
    templates = extract.load_templates().get(kind, {})

    crop = frame[y0:y1, x0:x1].copy()
    up = upscale(crop, factor)
    label_h = 16
    canvas = np.full((up.shape[0] + label_h, up.shape[1], 3), 255, dtype=np.uint8)
    canvas[label_h:, :, :] = up

    for gx0, gy0, gx1, gy1 in glyph_boxes:
        rx0, ry0 = (gx0 - x0) * factor, (gy0 - y0) * factor + label_h
        rx1, ry1 = (gx1 - x0) * factor, (gy1 - y0) * factor + label_h
        cv2.rectangle(canvas, (rx0, ry0), (rx1, ry1), (0, 200, 0), 2)
        gcrop = cv2.cvtColor(frame[gy0:gy1, gx0:gx1], cv2.COLOR_BGR2GRAY)
        if kind == "clock":
            gcrop = 255 - gcrop
        ch, score = extract.classify_glyph(gcrop, templates) if templates else ("?", 0)
        cv2.putText(canvas, f"{ch}:{score:.2f}", (rx0, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 120, 0), 1, cv2.LINE_AA)
    return canvas


def hstack_pad(imgs, gap=14, bg=255):
    h = max(im.shape[0] for im in imgs)
    total_w = sum(im.shape[1] for im in imgs) + gap * (len(imgs) - 1)
    canvas = np.full((h, total_w, 3), bg, dtype=np.uint8)
    x = 0
    for im in imgs:
        canvas[0:im.shape[0], x:x + im.shape[1]] = im
        x += im.shape[1] + gap
    return canvas


def vstack_pad(imgs, gap=20, bg=255):
    w = max(im.shape[1] for im in imgs)
    total_h = sum(im.shape[0] for im in imgs) + gap * (len(imgs) - 1)
    canvas = np.full((total_h, w, 3), bg, dtype=np.uint8)
    y = 0
    for im in imgs:
        canvas[y:y + im.shape[0], 0:im.shape[1]] = im
        y += im.shape[0] + gap
    return canvas


def label_strip(text, width, h=22):
    strip = np.full((h, width, 3), 255, dtype=np.uint8)
    cv2.putText(strip, text, (2, h - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (20, 20, 20), 1, cv2.LINE_AA)
    return strip


def render_spike(match, field, prev, spike, nxt, factor=10):
    boxes = json.loads((DATA_DIR / f"{match}_overlay_boxes.json").read_text())["boxes"]
    box = box_of(boxes, field)
    kind = field_kind(field)

    panels = []
    for tag, r in (("prev", prev), ("SPIKE", spike), ("next", nxt)):
        frame = get_frame(match, r["frame"])
        img = annotate_field_crop(frame, box, kind, factor)
        cap = f"{tag} f{r['frame']} t={r['t']}s raw={r['raw']!r} v={r['v']}"
        panels.append(vstack_pad([label_strip(cap, img.shape[1]), img], gap=2))
    row = hstack_pad(panels)
    title = label_strip(f"{match} / {field}  (kind={kind})", row.shape[1], h=26)
    return vstack_pad([title, row], gap=4)


def render_wide_event(match, frame_idxs, tags):
    """Full scorebug region (union of all field boxes) for a set of frames --
    for events that hit multiple fields at once."""
    boxes = json.loads((DATA_DIR / f"{match}_overlay_boxes.json").read_text())["boxes"]
    all_boxes = []
    for k, v in boxes.items():
        if isinstance(v, dict):
            all_boxes.append(v["box"])
        else:
            all_boxes.extend(b["box"] for b in v)
    x0 = min(b[0] for b in all_boxes) - 10
    y0 = min(b[1] for b in all_boxes) - 10
    x1 = max(b[2] for b in all_boxes) + 10
    y1 = max(b[3] for b in all_boxes) + 10

    panels = []
    for tag, idx in zip(tags, frame_idxs):
        frame = get_frame(match, idx)
        crop = frame[y0:y1, x0:x1]
        up = upscale(crop, 2)
        cap = f"{tag} frame {idx} (t={idx / 60:.2f}s)"
        panels.append(vstack_pad([label_strip(cap, up.shape[1]), up], gap=2))
    return vstack_pad(panels, gap=10)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    spikes = json.loads((pathlib.Path(__file__).parent / "spikes_selected.json").read_text())

    for i, s in enumerate(spikes):
        img = render_spike(s["match"], s["field"], s["prev"], s["spike"], s["next"])
        out = OUT_DIR / f"{i:02d}_{s['match']}_{s['field'].replace('[','_').replace(']','')}.png"
        cv2.imwrite(str(out), img)
        print(f"[save] {out}")

    # match4's synchronized multi-field corruption -- full scorebug region
    img = render_wide_event("match4", [6076, 6078, 6080], ["prev", "SPIKE", "next"])
    cv2.imwrite(str(OUT_DIR / "wide_match4_f6078.png"), img)
    img = render_wide_event("match4", [6256, 6258, 6260], ["prev", "SPIKE", "next"])
    cv2.imwrite(str(OUT_DIR / "wide_match4_f6258.png"), img)
    print("[save] match4 wide-event frames")

    # match8's chronic near-zero-confidence red_score/red_badges -- one
    # representative frame, no spike involved (value never changes), just
    # to see what the box crop / segmentation actually look like.
    for field in ["red_score", "red_badges[0]"]:
        boxes = json.loads((DATA_DIR / "match8_overlay_boxes.json").read_text())["boxes"]
        box = box_of(boxes, field)
        frame = get_frame("match8", 3000)
        img = annotate_field_crop(frame, box, field_kind(field), factor=10)
        cap = f"match8 / {field}  frame 3000 (chronic low-confidence, value never changes)"
        out_img = vstack_pad([label_strip(cap, img.shape[1]), img], gap=2)
        out = OUT_DIR / f"match8_{field.replace('[','_').replace(']','')}.png"
        cv2.imwrite(str(out), out_img)
        print(f"[save] {out}")


if __name__ == "__main__":
    main()
