"""PNG loading and image preprocessing.

Two pure functions: load_image is the only one that touches disk;
preprocess_image is in-memory. The preprocessing steps are applied in
a fixed order (invert -> resize -> normalize -> gamma -> vertical
flip) so that "what's at the top of the PNG" lands at the
high-frequency end of the synthesized spectrogram.
"""

from __future__ import annotations

from pathlib import Path
from typing import Union

import numpy as np
from PIL import Image

from .config import SynthesisConfig

PathLike = Union[str, Path]


def load_image(path: PathLike) -> np.ndarray:
    """Load a PNG and reduce it to an 8-bit grayscale ``(H, W)`` array.

    Handles palettized (``"P"``), alpha (``"RGBA"``/``"LA"``), and the
    standard ``"RGB"``/``"L"`` modes. Transparent pixels are composited
    over opaque white so they read as silence (zero magnitude) rather
    than full-amplitude.
    """
    with Image.open(path) as src:
        img = src
        # palette to RGBA so the rest of the pipeline can treat it as a
        # regular image with potential transparency.
        if img.mode == "P":
            img = img.convert("RGBA")
        # composite alpha over opaque white. Pillow's alpha_composite
        # needs both operands in RGBA.
        if img.mode in ("RGBA", "LA"):
            rgba = img.convert("RGBA")
            background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            img = Image.alpha_composite(background, rgba)
        # BT.601 luminance via Pillow's "L" mode is fine for v1.
        gray = img.convert("L")
        return np.asarray(gray, dtype=np.uint8).copy()


_RESAMPLE_FILTERS = {
    "NEAREST": Image.Resampling.NEAREST,
    "BILINEAR": Image.Resampling.BILINEAR,
    "BICUBIC": Image.Resampling.BICUBIC,
    "LANCZOS": Image.Resampling.LANCZOS,
    "BOX": Image.Resampling.BOX,
    "HAMMING": Image.Resampling.HAMMING,
}


def preprocess_image(img: np.ndarray, config: SynthesisConfig) -> np.ndarray:
    """Apply the five preprocessing steps in order.

    Returns a ``float32`` array of shape ``(target_rows, target_cols)``,
    values in ``[0, 1]``, with row 0 corresponding to the lowest
    frequency in the synthesized spectrogram.
    """
    if img.ndim != 2:
        raise ValueError(
            f"preprocess_image expects a 2-D grayscale array; got shape {img.shape}"
        )
    if img.dtype != np.uint8:
        raise ValueError(
            f"preprocess_image expects dtype uint8; got {img.dtype}"
        )

    try:
        resample = _RESAMPLE_FILTERS[config.resample_filter.upper()]
    except KeyError as exc:
        raise ValueError(
            f"Unknown resample_filter {config.resample_filter!r}; "
            f"choose one of {sorted(_RESAMPLE_FILTERS)}."
        ) from exc

    # 1. optional invert (stay in uint8 so it's exact).
    arr_u8 = (255 - img) if config.invert_intensity else img

    # 2. Lanczos (or configured) resize. PIL takes (W, H), not (H, W).
    pil = Image.fromarray(arr_u8, mode="L")
    pil = pil.resize((config.target_cols, config.target_rows), resample=resample)

    # 3. normalize to [0, 1] float32.
    arr = np.asarray(pil, dtype=np.float32) / np.float32(255.0)

    # 4. gamma. Default 1.0 is a no-op; the clip is defensive against
    # rounding drift outside [0, 1].
    if config.gamma != 1.0:
        arr = np.clip(arr, 0.0, 1.0) ** np.float32(config.gamma)

    # 5. vertical flip so row 0 ends up as the lowest frequency.
    return np.ascontiguousarray(np.flipud(arr), dtype=np.float32)
