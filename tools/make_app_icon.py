"""Rasterize the existing AdaptML node logo into Windows icon sizes."""

from pathlib import Path
from PIL import Image, ImageDraw

root = Path(__file__).resolve().parents[1]
size = 1024
im = Image.new("RGBA", (size, size))
d = ImageDraw.Draw(im)
d.rounded_rectangle((24, 24, 1000, 1000), radius=220, fill="#1762bd")
scale, ox, oy = 24, 128, 212


def point(x, y):
    return ox + x * scale, oy + y * scale


for line in [
    [(4, 21), (11, 8), (16, 4), (19, 14), (28, 7), (26, 21)],
    [(11, 8), (19, 14)],
    [(9, 19), (19, 14)],
]:
    d.line([point(*p) for p in line], fill="white", width=37, joint="curve")
for x, y in [(4, 21), (11, 8), (16, 4), (19, 14), (28, 7), (26, 21)]:
    cx, cy = point(x, y)
    d.ellipse(
        (cx - 57, cy - 57, cx + 57, cy + 57), fill="#1762bd", outline="white", width=31
    )
im = im.resize((256, 256), Image.Resampling.LANCZOS)
im.save(root / "assets/adaptml-icon.png")
im.save(
    root / "assets/adaptml.ico",
    sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)],
)
(root / "assets/adaptml-icon.rgba").write_bytes(
    im.resize((64, 64), Image.Resampling.LANCZOS).tobytes()
)
