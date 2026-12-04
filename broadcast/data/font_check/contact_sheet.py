#!/usr/bin/env python3
"""One-off: montage all 30 merged digit templates (3 kinds x 10 digits) into
one labeled contact sheet for a full visual legibility check, not just the
4 spot-checked earlier. Throwaway -- not part of the pipeline."""
import pathlib
import cv2
import numpy as np

ROOT = pathlib.Path(__file__).parent.parent.parent
TEMPLATES_DIR = ROOT / "data" / "digit_templates"

KINDS = ["score", "clock", "badge"]
CELL = 90

rows = []
for kind in KINDS:
    cells = []
    for d in "0123456789":
        path = TEMPLATES_DIR / kind / f"{d}.png"
        img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            cell = np.full((CELL, CELL), 64, dtype=np.uint8)
            cv2.putText(cell, "MISS", (5, CELL // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.4, 255, 1)
        else:
            h, w = img.shape
            scale = min((CELL - 10) / h, (CELL - 10) / w)
            img = cv2.resize(img, (int(w * scale), int(h * scale)))
            cell = np.zeros((CELL, CELL), dtype=np.uint8)
            oy, ox = (CELL - img.shape[0]) // 2, (CELL - img.shape[1]) // 2
            cell[oy:oy + img.shape[0], ox:ox + img.shape[1]] = img
        cell_bgr = cv2.cvtColor(cell, cv2.COLOR_GRAY2BGR)
        cv2.rectangle(cell_bgr, (0, 0), (CELL - 1, CELL - 1), (60, 60, 60), 1)
        cv2.putText(cell_bgr, d, (3, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 200, 0), 1, cv2.LINE_AA)
        cells.append(cell_bgr)
    row = np.hstack(cells)
    label = np.full((22, row.shape[1], 3), 25, dtype=np.uint8)
    cv2.putText(label, kind, (5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    rows.append(np.vstack([label, row]))

sheet = np.vstack(rows)
out = TEMPLATES_DIR / "contact_sheet.png"
cv2.imwrite(str(out), sheet)
print(f"[ok] {out} {sheet.shape}")
