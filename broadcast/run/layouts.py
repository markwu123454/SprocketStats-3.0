"""Broadcast layouts per event: where the field is on screen and which overlays to ignore.

It describes the broadcast frame, so it lives in broadcast/: tracking (mtmct) uses it to
decide which robot dots count, and ocr uses it to mask printed digits before reading.

Each event's video crew places cameras differently, so these are measured per event from a
frame of its broadcast. All coordinates are fractions of frame width/height (0..1).

    field      polygon around the field carpet; robot dots outside it are ignored
    overlays   boxes holding printed digits/team numbers (score bar, captions): greyed out
               before OCR and kept clear of labels
    drop       boxes where spotter dots are ignored even inside the field
    view       (top, bottom) band of the frame drawn in the labelled video
"""

from dataclasses import dataclass, field as _field

import cv2
import numpy as np


@dataclass(frozen=True)
class Layout:
    name: str
    field: tuple
    overlays: tuple = ()
    drop: tuple = ()
    view: tuple = (0.0, 1.0)
    notes: str = ""

    def _poly(self, w, h):
        return np.array([(x * w, y * h) for x, y in self.field], np.float32)

    def in_field(self, x, y, w, h) -> bool:
        return cv2.pointPolygonTest(self._poly(w, h), (float(x), float(y)), False) >= 0

    def in_drop(self, x, y, w, h) -> bool:
        return any(x0 * w <= x <= x1 * w and y0 * h <= y <= y1 * h for x0, y0, x1, y1 in self.drop)

    def keeps(self, x, y, w, h) -> bool:
        """Should a spotter dot at (x, y) be treated as a possible robot?"""
        return self.in_field(x, y, w, h) and not self.in_drop(x, y, w, h)

    def overlay_px(self, w, h):
        return [(int(x0 * w), int(y0 * h), int(x1 * w), int(y1 * h)) for x0, y0, x1, y1 in self.overlays]

    def view_px(self, h):
        return int(self.view[0] * h), int(self.view[1] * h)


# 2026 FIRST overlay, NE District broadcast (measured on 2026mabil): an overhead camera fills
# the top 65% of the frame, with close-up cameras below it. Score bar at the top centre,
# fuel counters and arrows in the top corners. Off-field: above the far wall and the
# drive-station corners, where the spotter put dots on people behind the glass.
_NE_VIEW = 700 / 1080  # kept exact so 2026mabil results stay identical to earlier runs
MABIL = Layout(
    name="ne-overhead",
    field=((0.05, 0.04), (0.95, 0.04), (0.95, 0.25), (1.0, 0.25), (1.0, _NE_VIEW),
           (0.0, _NE_VIEW), (0.0, 0.25), (0.05, 0.25)),
    overlays=((0.22, 0.0, 0.78, 0.16), (0.0, 0.05, 0.19, 0.115), (0.81, 0.05, 1.0, 0.115)),
    drop=((0.0, 0.05, 0.19, 0.115), (0.81, 0.05, 1.0, 0.115)),
    view=(0.0, _NE_VIEW),
    notes="overhead view; robots ~100 px; bumper digits 8-12 px",
)

# FiM (Michigan) broadcasts: one wide side camera from the stands, full-width score bar over
# the top 24%, event caption at the bottom centre. The field is a trapezoid (perspective).
_FIM_OVERLAYS = ((0.0, 0.0, 1.0, 0.24), (0.32, 0.93, 0.68, 0.995))

MILAK = Layout(  # 2026milak (Lakeview): low camera, field in the lower third
    name="fim-lakeview",
    field=((0.155, 0.62), (0.84, 0.62), (0.995, 0.86), (0.995, 0.905), (0.005, 0.905), (0.005, 0.86)),
    overlays=_FIM_OVERLAYS,
    view=(0.0, 0.93),
    notes="side view; robots ~60-90 px",
)

MIMAR = Layout(  # 2026mimar (Marysville): higher camera, field in the middle band
    name="fim-marysville",
    field=((0.19, 0.455), (0.85, 0.455), (0.975, 0.72), (0.02, 0.68)),
    overlays=_FIM_OVERLAYS,
    view=(0.0, 0.76),
    notes="side view; robots ~60-90 px",
)

# 2026cascmp (FIRST California Southern State Championship): one wide side camera from the
# stands over the top 65%, two close-up cameras below it, so it is closer to FiM than to NE.
# Measured on 2026cascmp_sf1m1. Besides the usual score bar / fuel counters / arrows / caption,
# the driver-station displays in both far corners print TEAM NUMBERS (e.g. "5474", "3476");
# they sit above the carpet but inside CROP_HALF of a robot at the far corners, so they are
# overlays too or they would be read as that robot's bumper.
CASCMP = Layout(
    name="ca-socal-side",
    field=((0.10, 0.355), (0.90, 0.355), (1.0, 0.42), (1.0, 0.65), (0.0, 0.65), (0.0, 0.42)),
    overlays=((0.23, 0.0, 0.77, 0.16), (0.0, 0.05, 0.20, 0.115), (0.80, 0.05, 1.0, 0.115),
              (0.0, 0.25, 0.14, 0.31), (0.86, 0.25, 1.0, 0.31), (0.10, 0.935, 0.90, 1.0)),
    view=(0.0, 0.655),
    notes="side view; robots ~80-150 px; corner driver-station displays show team numbers",
)

# FIRST Championship (Houston) broadcasts, divisions and Einstein alike: a wide side camera over
# the top 65%, a stone-arch band, two close-ups below. Measured on 2026cmptx_sf12m1 (Einstein)
# and 2026gal_qm87 (Galileo); the score bar differs (alliance names vs RED/BLUE) but not its box.
# The far corners hold arena scoreboard displays that print digits, masked like CASCMP's.
CHAMPS = Layout(
    name="first-champs-side",
    field=((0.10, 0.20), (0.90, 0.20), (1.0, 0.26), (1.0, 0.655), (0.0, 0.655), (0.0, 0.26)),
    overlays=((0.23, 0.0, 0.77, 0.155), (0.0, 0.05, 0.13, 0.11), (0.80, 0.05, 1.0, 0.11),
              (0.0, 0.11, 0.10, 0.21), (0.90, 0.11, 1.0, 0.21), (0.26, 0.91, 0.74, 0.98)),
    view=(0.0, 0.655),
    notes="side view; robots ~90-160 px; Einstein score bar shows alliance names, not RED/BLUE",
)

LAYOUTS = {"2026mabil": MABIL, "2026milak": MILAK, "2026mimar": MIMAR, "2026cascmp": CASCMP,
           "2026cmptx": CHAMPS, "2026gal": CHAMPS}

# Non-broadcast angles of one match, for multi-camera work, keyed "<match>_<angle>" (the stems in
# pipelines/data/multiview.json). They are per match, not per event, because the camera moves
# between matches: "orbit" is FRC 1690's driver-station camera, so it sits at whichever station
# 1690 drives from, and "stands" is FRC 1676's camera, re-framed between matches. Neither has
# overlays. Hand-measured on a mid-match frame; the orbit polygons are not projected from the
# solved pose because its k1-only lens model folds points past the lens's valid range back into
# the frame, which made the projected outline spill into the stands.
_ORBIT = "FRC 1690 driver-station fisheye, 4K; robots ~80 px far to 500+ px near"
_STANDS = "FRC 1676 stands camera, 1080p; AprilTags too small to decode, bumper text 11-29 px"
LAYOUTS.update({
    "2026cmptx_sf2m1_orbit": Layout(
        name="orbit-red", notes=_ORBIT,
        field=((0.0, 0.42), (0.20, 0.32), (0.70, 0.30), (1.0, 0.52), (1.0, 1.0), (0.0, 1.0))),
    "2026cmptx_sf12m1_orbit": Layout(
        name="orbit-blue", notes=_ORBIT,
        field=((0.0, 0.52), (0.38, 0.28), (0.75, 0.24), (1.0, 0.45), (1.0, 1.0), (0.0, 1.0))),
    "2026cmptx_sf13m1_orbit": Layout(
        name="orbit-blue", notes=_ORBIT,
        field=((0.0, 0.62), (0.40, 0.38), (0.68, 0.34), (1.0, 0.50), (1.0, 1.0), (0.0, 1.0))),
    "2026gal_qm87_orbit": Layout(
        name="orbit-blue-corner", notes=_ORBIT,
        field=((0.27, 0.42), (0.99, 0.43), (0.99, 0.81), (0.92, 0.96), (0.25, 0.99), (0.10, 0.92))),
    "2026cmptx_sf2m1_stands": Layout(
        name="stands-1676", notes=_STANDS, field=((0.15, 0.47), (0.93, 0.47), (0.97, 0.72), (0.05, 0.72))),
    "2026cmptx_sf12m1_stands": Layout(
        name="stands-1676", notes=_STANDS, field=((0.17, 0.46), (0.93, 0.46), (0.98, 0.73), (0.03, 0.73))),
    "2026cmptx_sf13m1_stands": Layout(
        name="stands-1676", notes=_STANDS, field=((0.12, 0.61), (0.85, 0.61), (0.92, 0.83), (0.03, 0.83))),
})


def layout_for(match_key: str) -> Layout:
    if match_key in LAYOUTS:  # a non-broadcast angle, "<match>_<angle>"
        return LAYOUTS[match_key]
    if match_key.count("_") > 1:  # TBA match keys have one "_"; the event's broadcast layout would be wrong
        raise SystemExit(f"No layout for camera angle {match_key!r}. Measure its field outline from a "
                         f"mid-match frame and add it to LAYOUTS in broadcast/run/layouts.py.")
    event = match_key.split("_")[0]
    if event not in LAYOUTS:
        raise SystemExit(f"No broadcast layout for event {event!r}. Measure one from a frame of its "
                         f"video and add it to broadcast/run/layouts.py (see the existing entries).")
    return LAYOUTS[event]
