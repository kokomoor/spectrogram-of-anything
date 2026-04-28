"""PNG load + preprocess pipeline (architecture.md §6).

Two pure functions. `load_image` is the only place that performs disk I/O;
`preprocess_image` is fully in-memory.
"""

from __future__ import annotations

from pathlib import Path
from typing import Union

import numpy as np
from PIL import Image

from .config import SynthesisConfig

PathLike = Union[str, Path]


def load_image(path: PathLike) -> np.ndarray:
    """Load a PNG and reduce it to an 8-bit grayscale `(H, W)` array.

    Handles palettized (`"P"`), alpha (`"RGBA"`/`"LA"`), and standard
    `"RGB"`/`"L"` modes. Transparent regions are composited over opaque
    white so they read as silence rather than full-amplitude (architecture
    §6.1 step 3).
    """
    with Image.open(path) as src:
        img = src
        # §6.1 step 2: palette → RGBA so the rest of the pipeline can treat
        # it as a regular image with potential transparency.
        if img.mode == "P":
            img = img.convert("RGBA")
        # §6.1 step 3: composite alpha over opaque white. Pillow's
        # alpha_composite needs both operands in RGBA.
        if img.mode in ("RGBA", "LA"):
            rgba = img.convert("RGBA")
            background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            img = Image.alpha_composite(background, rgba)
        # §6.1 step 4: BT.601 luminance via Pillow's "L" mode (acceptable
        # for v1; see architecture note).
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
    """Apply the five §6.2 preprocessing steps in order.

    Returns a `float32` array of shape `(target_rows, target_cols)`,
    values in `[0, 1]`, with row 0 = lowest frequency.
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

    # §6.2 step 1: optional invert (uint8 domain so it stays exact).
    arr_u8 = (255 - img) if config.invert_intensity else img

    # §6.2 step 2: Lanczos (or configured) resize. PIL takes (W, H), not (H, W).
    pil = Image.fromarray(arr_u8, mode="L")
    pil = pil.resize((config.target_cols, config.target_rows), resample=resample)

    # §6.2 step 3: normalize to [0, 1] float32.
    arr = np.asarray(pil, dtype=np.float32) / np.float32(255.0)

    # §6.2 step 4: gamma. Default 1.0 is a no-op; clip is defensive against
    # rounding drift outside [0, 1].
    if config.gamma != 1.0:
        arr = np.clip(arr, 0.0, 1.0) ** np.float32(config.gamma)

    # §6.2 step 5: vertical flip so row 0 = lowest frequency end-to-end.
    return np.ascontiguousarray(np.flipud(arr), dtype=np.float32)
