"""Tests for image_io."""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from spectrogram_of_anything.config import SynthesisConfig
from spectrogram_of_anything.image_io import load_image, preprocess_image


def test_load_grayscale_returns_uint8_2d(gray_8x8_path: Path) -> None:
    arr = load_image(gray_8x8_path)
    assert arr.dtype == np.uint8
    assert arr.shape == (8, 8)


def test_load_rgba_composites_transparent_to_white(
    rgba_with_alpha_4x4_path: Path,
) -> None:
    arr = load_image(rgba_with_alpha_4x4_path)
    assert arr.shape == (4, 4)
    # left half started opaque-black, should stay near 0
    assert arr[:, :2].max() <= 5
    # right half started transparent and was composited over white, so ~255
    assert arr[:, 2:].min() >= 250


def test_load_palettized_p_mode(palette_p_4x4_path: Path) -> None:
    arr = load_image(palette_p_4x4_path)
    assert arr.shape == (4, 4)
    assert arr.dtype == np.uint8
    # Palette had only black / white; luminance must be near those extremes.
    uniq = np.unique(arr)
    assert (uniq <= 5).any() and (uniq >= 250).any()


def test_preprocess_resizes_to_config_grid(gray_8x8_path: Path) -> None:
    cfg = SynthesisConfig().with_overrides(target_rows=64, target_cols=128)
    raw = load_image(gray_8x8_path)
    out = preprocess_image(raw, cfg)
    assert out.shape == (64, 128)
    assert out.dtype == np.float32
    assert 0.0 <= out.min() and out.max() <= 1.0


def test_preprocess_flip_puts_png_top_at_high_frequency_row(
    bright_top_8x8_path: Path,
) -> None:
    """PNG top half is bright. The pipeline is set up so that row 0 of the
    output array corresponds to the lowest frequency, which means the top
    of the PNG (originally row 0 in PIL) ends up at the last row of the
    array after the flip, i.e. at the high-frequency end."""
    cfg = SynthesisConfig().with_overrides(target_rows=8, target_cols=8)
    raw = load_image(bright_top_8x8_path)
    out = preprocess_image(raw, cfg)
    assert out[-1, :].mean() > out[0, :].mean(), (
        "Expected the bright top of the PNG to land at the high-frequency "
        "end (last row) after the vertical flip in preprocess_image."
    )


def test_invert_intensity_swaps_extremes(gray_8x8_path: Path) -> None:
    cfg_a = SynthesisConfig().with_overrides(target_rows=8, target_cols=8)
    cfg_b = cfg_a.with_overrides(invert_intensity=True)
    raw = load_image(gray_8x8_path)
    out_a = preprocess_image(raw, cfg_a)
    out_b = preprocess_image(raw, cfg_b)
    np.testing.assert_allclose(out_a + out_b, 1.0, atol=1.0 / 255.0)


def test_gamma_greater_than_one_darkens_midtones(gray_8x8_path: Path) -> None:
    cfg_lin = SynthesisConfig().with_overrides(target_rows=8, target_cols=8)
    cfg_dim = cfg_lin.with_overrides(gamma=2.2)
    raw = load_image(gray_8x8_path)
    out_lin = preprocess_image(raw, cfg_lin)
    out_dim = preprocess_image(raw, cfg_dim)
    interior = (out_lin > 0.05) & (out_lin < 0.95)
    assert interior.any(), "test fixture lacks midtones"
    assert out_dim[interior].mean() < out_lin[interior].mean()


def test_preprocess_rejects_non_2d_input() -> None:
    cfg = SynthesisConfig()
    with pytest.raises(ValueError, match="2-D"):
        preprocess_image(np.zeros((4, 4, 3), dtype=np.uint8), cfg)


def test_preprocess_rejects_non_uint8_input() -> None:
    cfg = SynthesisConfig()
    with pytest.raises(ValueError, match="uint8"):
        preprocess_image(np.zeros((4, 4), dtype=np.float32), cfg)


def test_unknown_resample_filter_raises() -> None:
    cfg = SynthesisConfig().with_overrides(resample_filter="WHARGARBL")
    with pytest.raises(ValueError, match="resample_filter"):
        preprocess_image(np.zeros((4, 4), dtype=np.uint8), cfg)
