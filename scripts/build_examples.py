"""Generate the bundled example PNGs (checkerboard, face, text).

Run from the repo root:

    python scripts/build_examples.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

DST = Path(__file__).resolve().parent.parent / "examples" / "sample_inputs"
SIZE = 512


def _save(arr: np.ndarray | Image.Image, name: str) -> Path:
    DST.mkdir(parents=True, exist_ok=True)
    path = DST / name
    if isinstance(arr, np.ndarray):
        Image.fromarray(arr).save(path)
    else:
        arr.save(path)
    return path


def build_checkerboard() -> Path:
    """8x8 checker, scaled 64x with nearest-neighbour to 512x512."""
    base = np.indices((8, 8)).sum(axis=0) % 2
    base = (base * 255).astype(np.uint8)
    img = Image.fromarray(base, mode="L").resize((SIZE, SIZE), Image.Resampling.NEAREST)
    return _save(img, "checkerboard.png")


def build_face() -> Path:
    """Synthetic 'face': circle, eyes, nose, mouth, drawn with Pillow."""
    img = Image.new("L", (SIZE, SIZE), color=0)
    draw = ImageDraw.Draw(img)
    cx = cy = SIZE // 2
    r = SIZE // 2 - 30
    # face oval
    draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=200)
    # eyes
    eye_y = cy - r // 3
    eye_dx = r // 2
    eye_r = r // 8
    draw.ellipse((cx - eye_dx - eye_r, eye_y - eye_r, cx - eye_dx + eye_r, eye_y + eye_r), fill=30)
    draw.ellipse((cx + eye_dx - eye_r, eye_y - eye_r, cx + eye_dx + eye_r, eye_y + eye_r), fill=30)
    # nose
    draw.polygon(
        [(cx, cy - r // 6), (cx - r // 10, cy + r // 6), (cx + r // 10, cy + r // 6)],
        fill=120,
    )
    # mouth
    draw.arc((cx - r // 2, cy + r // 8, cx + r // 2, cy + r // 1), start=20, end=160, fill=30, width=10)
    return _save(img, "face.png")


def _load_default_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Best-effort large font; fallback to the bitmap default if no TTF found."""
    candidates = [
        "/System/Library/Fonts/Helvetica.ttc",
        "/Library/Fonts/Arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ]
    for c in candidates:
        try:
            return ImageFont.truetype(c, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def build_text() -> Path:
    """The word HELLO rendered at large size."""
    img = Image.new("L", (SIZE, SIZE), color=0)
    draw = ImageDraw.Draw(img)
    font = _load_default_font(180)
    text = "HELLO"
    # Pillow >= 10 uses textbbox.
    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    pos = ((SIZE - tw) // 2 - bbox[0], (SIZE - th) // 2 - bbox[1])
    draw.text(pos, text, fill=255, font=font)
    return _save(img, "text.png")


def main() -> None:
    for builder in (build_checkerboard, build_face, build_text):
        path = builder()
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
