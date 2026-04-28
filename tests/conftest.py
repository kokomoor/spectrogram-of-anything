"""Shared pytest fixtures.

Generates the small deterministic test PNGs used across image_io / synthesis
tests. Files are written under `tests/fixtures/` and are version-controllable;
the fixture functions also return their paths so tests can stay hermetic.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

FIXTURES_DIR = Path(__file__).parent / "fixtures"


def _ensure_dir() -> None:
    FIXTURES_DIR.mkdir(parents=True, exist_ok=True)


@pytest.fixture(scope="session")
def gray_8x8_path() -> Path:
    """8x8 luminance gradient: row r has value r * (255 // 7)."""
    _ensure_dir()
    path = FIXTURES_DIR / "gray_8x8.png"
    arr = np.tile((np.arange(8) * (255 // 7)).astype(np.uint8)[:, None], (1, 8))
    Image.fromarray(arr, mode="L").save(path)
    return path


@pytest.fixture(scope="session")
def rgba_with_alpha_4x4_path() -> Path:
    """4x4 RGBA with the right half transparent."""
    _ensure_dir()
    path = FIXTURES_DIR / "rgba_with_alpha_4x4.png"
    rgba = np.zeros((4, 4, 4), dtype=np.uint8)
    rgba[..., :3] = 0           # opaque pixels are pure black
    rgba[:, :2, 3] = 255        # left half opaque
    rgba[:, 2:, 3] = 0          # right half transparent
    Image.fromarray(rgba, mode="RGBA").save(path)
    return path


@pytest.fixture(scope="session")
def palette_p_4x4_path() -> Path:
    """4x4 mode-P (palettized) image with two palette entries."""
    _ensure_dir()
    path = FIXTURES_DIR / "palette_p_4x4.png"
    indices = np.array(
        [[0, 0, 1, 1],
         [0, 0, 1, 1],
         [1, 1, 0, 0],
         [1, 1, 0, 0]],
        dtype=np.uint8,
    )
    img = Image.fromarray(indices, mode="P")
    palette = [0, 0, 0, 255, 255, 255] + [0] * (256 * 3 - 6)
    img.putpalette(palette)
    img.save(path)
    return path


@pytest.fixture(scope="session")
def bright_top_8x8_path() -> Path:
    """8x8 image, top half white, bottom half black. Used to check flip."""
    _ensure_dir()
    path = FIXTURES_DIR / "bright_top_8x8.png"
    arr = np.zeros((8, 8), dtype=np.uint8)
    arr[:4, :] = 255
    Image.fromarray(arr, mode="L").save(path)
    return path
