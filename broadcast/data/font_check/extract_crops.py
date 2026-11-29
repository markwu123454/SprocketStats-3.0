#!/usr/bin/env python3
"""One-off: grab real score-box crops from match1/2/3 at a late-match frame
(so scores are multi-digit and varied, not just the pre-match "0") for visual
font comparison. Not part of the pipeline -- throwaway script for the
font-identification check requested directly in chat."""
import json, pathlib
import cv2

ROOT = pathlib.Path(__file__).parent.parent.parent.parent
OUT = pathlib.Path(__file__).parent

for match in ("match1", "match2", "match3"):
    boxes_path = ROOT / "broadcast" / "data" / f"{match}_overlay_boxes.json"
    video_path = ROOT / f"{match}.mp4"
    data = json.loads(boxes_path.read_text())
    boxes = data["boxes"]

    cap = cv2.VideoCapture(str(video_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    # Late in the match (not the very end -- avoid post-match graphics) so
    # scores are non-trivial and multi-digit.
    frame_idx = int(total * 0.75)
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        print(f"[warn] {match}: could not read frame {frame_idx}")
        continue

    for role in ("blue_score", "red_score", "clock"):
        if role not in boxes:
            continue
        x0, y0, x1, y1 = boxes[role]["box"]
        crop = frame[y0:y1, x0:x1]
        crop_up = cv2.resize(crop, None, fx=6, fy=6, interpolation=cv2.INTER_NEAREST)
        out_path = OUT / f"{match}_{role}_real.png"
        cv2.imwrite(str(out_path), crop_up)
        print(f"[ok] {out_path} ({x1-x0}x{y1-y0} -> {crop_up.shape[1]}x{crop_up.shape[0]})")
