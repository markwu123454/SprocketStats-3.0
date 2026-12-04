#!/usr/bin/env python3
"""One-off: render the same digit strings shown in the real match1/2/3 crops
with the two cheesy-arena candidate fonts (futura-lt-bold.otf, futura-lt.otf),
white-on-color to match the real chip style, and stack real-vs-rendered for a
direct visual check. Not part of the pipeline -- throwaway script for the
font-identification check requested directly in chat."""
import pathlib
from PIL import Image, ImageDraw, ImageFont

HERE = pathlib.Path(__file__).parent

# (match, role, digit string as seen in the extracted crop, bg color BGR->RGB)
CASES = [
    ("match1", "blue_score", "141", (23, 113, 182)),
    ("match2", "red_score", "600", (192, 40, 42)),
    ("match3", "blue_score", "251", (23, 113, 182)),
]

FONTS = {
    "futura-lt-bold": HERE / "futura-lt-bold.otf",
    "futura-lt": HERE / "futura-lt.otf",
}

RENDER_H = 240  # match the 6x-upscaled real crop height ballpark


def render_text(text, font_path, height, bg_rgb):
    font = ImageFont.truetype(str(font_path), size=int(height * 0.8))
    tmp = Image.new("RGB", (10, 10))
    d = ImageDraw.Draw(tmp)
    bbox = d.textbbox((0, 0), text, font=font)
    w = bbox[2] - bbox[0] + 20
    img = Image.new("RGB", (w, height), bg_rgb)
    d = ImageDraw.Draw(img)
    d.text((10 - bbox[0], (height - (bbox[3] - bbox[1])) // 2 - bbox[1]), text, font=font, fill=(255, 255, 255))
    return img


for match, role, text, bg in CASES:
    real_path = HERE / f"{match}_{role}_real.png"
    real = Image.open(real_path)
    real = real.resize((int(real.width * RENDER_H / real.height), RENDER_H))

    panels = [real]
    labels = ["REAL"]
    for name, path in FONTS.items():
        rendered = render_text(text, path, RENDER_H, bg)
        panels.append(rendered)
        labels.append(name)

    total_w = sum(p.width for p in panels) + 20 * (len(panels) - 1)
    combined = Image.new("RGB", (total_w, RENDER_H + 30), (30, 30, 30))
    d = ImageDraw.Draw(combined)
    x = 0
    for p, label in zip(panels, labels):
        combined.paste(p, (x, 30))
        d.text((x, 5), label, fill=(255, 255, 255))
        x += p.width + 20

    out_path = HERE / f"{match}_{role}_compare.png"
    combined.save(out_path)
    print(f"[ok] {out_path}")
