"""The owner's 2026 REBUILT top-down field diagram, redrawn in code (the original image was
only pasted into a chat, not saved). Drawn in its own 2000 x 977 px frame, measured off it.
As in the original, blue's trench and hub mirror red's left-right, while blue's wall pieces
(depot, tower, outpost) are red's rotated 180 degrees.

Field (x, y) metres (WPILib, blue wall at x=0) -> diagram px: ((FL - x) * SX, y * SY).
Checked against the 2026 tag layout: red hub centre (11.92, 4.03) -> (558, 488), the
outpost tags land on the grey edge marks, the tower tags on the dark tower block.
"""
import cv2
import numpy as np

W0, H0 = 2000, 977
FL, FW = 16.541, 8.069
SX, SY = W0 / FL, H0 / FW

WHITE = (255, 255, 255)
YELLOW, YELLOW_EDGE = (0, 215, 255), (0, 150, 190)
GREY_L, GREY_M, GREY_D, CHARCOAL = (215, 215, 215), (170, 170, 170), (105, 105, 105), (51, 51, 51)
RED = {"bright": (0, 0, 224), "dark1": (0, 0, 184), "dark2": (0, 0, 166), "cap": (0, 0, 210),
       "pink": (140, 140, 214)}
BLUE = {"bright": (228, 116, 0), "dark1": (214, 100, 0), "dark2": (176, 82, 0), "cap": (222, 108, 0),
        "pink": (222, 178, 138)}


def field_to_diagram(x, y, w=W0, h=H0):
    return (FL - x) * w / FL, y * h / FW


def _fuel(img, x0, y0, cols, rows, d=18.3):
    r = int(d / 2)
    for i in range(cols):
        for j in range(rows):
            c = (int(round(x0 + r + i * d)), int(round(y0 + r + j * d)))
            cv2.circle(img, c, r, YELLOW, -1, cv2.LINE_AA)
            cv2.circle(img, c, r, YELLOW_EDGE, 1, cv2.LINE_AA)


def _hexagon(cx, cy, r):
    return np.array([(cx + r * np.cos(a), cy + r * np.sin(a)) for a in np.radians(range(0, 360, 60))],
                    np.int32)


def _half(p, part):
    """One alliance's structures on the left half (red side as drawn in the original).
    part="trench": alliance line, trench and hub (the original mirrors these left-right);
    part="wall": depot, tower and outpost mark (the original rotates these 180 degrees)."""
    img = np.full((H0, W0, 3), 255, np.uint8)
    mask = np.zeros((H0, W0), np.uint8)

    def rect(x0, y0, x1, y1, col, th=-1):
        cv2.rectangle(img, (x0, y0), (x1, y1), col, th)
        cv2.rectangle(mask, (x0, y0), (x1, y1), 255, th if th > 0 else -1)

    def poly(pts, col, closed, th):
        cv2.polylines(img, [np.asarray(pts, np.int32)], closed, col, th, cv2.LINE_AA)
        cv2.polylines(mask, [np.asarray(pts, np.int32)], closed, 255, th)

    if part == "wall":
        rect(2, 194, 80, 318, p["bright"], 5)                                    # depot
        _fuel(img, 4, 199, 4, 6, 18.5); cv2.rectangle(mask, (0, 192), (82, 320), 255, -1)
        rect(0, 465, 135, 582, CHARCOAL)                                         # tower
        for yy in (474, 573):
            rect(0, yy - 2, 128, yy + 2, GREY_M)
        poly([(0, 480), (40, 523), (0, 568)], GREY_M, False, 4)
        rect(126, 452, 131, 595, p["bright"])
        rect(0, 845, 3, 945, GREY_M)                                             # outpost
        return img, mask
    rect(482, 0, 487, H0, p["bright"])                     # alliance line
    rect(549, 0, 569, 192, p["bright"])                    # upper bar
    rect(553, 842, 566, H0, p["bright"])                   # lower bar
    rect(490, 192, 549, 785, p["dark1"]); rect(549, 192, 628, 785, p["dark2"])  # trench body
    rect(482, 155, 631, 192, p["cap"]); rect(482, 785, 631, 822, p["cap"])      # end caps
    rect(547, 155, 549, 192, GREY_L); rect(569, 155, 571, 192, GREY_L)
    rect(540, 795, 578, 822, WHITE); rect(549, 798, 569, 820, GREY_M)            # lower post
    poly([(540, 822), (540, 832), (548, 842), (570, 842), (578, 832), (578, 822)], p["bright"], False, 5)
    # hub: grey base, coloured square, translucent hexagon, dark core, open bracket toward the centre
    rect(558, 400, 664, 578, GREY_L, 14)
    poly([(572, 406), (650, 406), (660, 416), (660, 566), (650, 574), (572, 574)], GREY_D, False, 4)
    rect(490, 415, 630, 560, (225, 225, 225))
    rect(503, 432, 620, 550, p["bright"])
    hexa = _hexagon(560, 488, 75)
    cv2.fillPoly(img, [hexa], p["pink"], cv2.LINE_AA); cv2.fillPoly(mask, [hexa], 255)
    cv2.polylines(img, [hexa], True, (200, 200, 200), 2, cv2.LINE_AA)
    cv2.fillPoly(img, [_hexagon(560, 488, 42)], CHARCOAL, cv2.LINE_AA)
    return img, mask


def render(width, height):
    base = np.full((H0, W0, 3), 255, np.uint8)
    cv2.rectangle(base, (998, 0), (1002, H0), GREY_L, -1)                 # centre line
    _fuel(base, 890, 210, 12, 15); _fuel(base, 890, 492, 12, 15)          # neutral-zone fuel
    # Blue trench is mirrored, so swap its two body shades to keep the lighter one on the left.
    blue_trench = {**BLUE, "dark1": BLUE["dark2"], "dark2": BLUE["dark1"]}
    layers = [(_half(RED, "trench"), None), (_half(RED, "wall"), None),
              (_half(blue_trench, "trench"), "flip"), (_half(BLUE, "wall"), "rotate")]
    for (img, mask), how in layers:
        if how == "flip":
            img, mask = cv2.flip(img, 1), cv2.flip(mask, 1)
        elif how == "rotate":
            img, mask = cv2.rotate(img, cv2.ROTATE_180), cv2.rotate(mask, cv2.ROTATE_180)
        base[mask > 0] = img[mask > 0]
    return cv2.resize(base, (width, height), interpolation=cv2.INTER_AREA)


if __name__ == "__main__":
    import sys
    cv2.imwrite(sys.argv[1], render(W0, H0))
