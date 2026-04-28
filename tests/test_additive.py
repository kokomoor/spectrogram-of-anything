"""Tests for additive synthesis (architecture.md §10)."""

from __future__ import annotations

import numpy as np
import pytest

from spectrogram_of_anything.additive import image_to_waveform_additive
from spectrogram_of_anything.config import SynthesisConfig
from spectrogram_of_anything.synthesis import (
    expected_length,
    image_row_frequencies,
    image_to_waveform,
)


def _small_cfg(**overrides) -> SynthesisConfig:
    base = SynthesisConfig().with_overrides(
        target_rows=32,
        target_cols=32,
        n_fft=512,
        hop_length=128,
        sample_rate=22_050,
        freq_min_hz=200.0,
        freq_max_hz=8_000.0,
        synth_mode="additive",
    )
    return base.with_overrides(**overrides) if overrides else base


def test_additive_single_bright_row_produces_peak_at_that_frequency() -> None:
    cfg = _small_cfg()
    img = np.zeros((cfg.target_rows, cfg.target_cols), dtype=np.float32)
    bright_row = 12
    img[bright_row, :] = 1.0  # constant amplitude across time

    y = image_to_waveform_additive(img, cfg)
    assert y.shape == (expected_length(cfg),)
    assert y.dtype == np.float32

    # FFT and locate the dominant frequency.
    spectrum = np.abs(np.fft.rfft(y))
    peak_bin = int(np.argmax(spectrum))
    peak_freq = peak_bin * cfg.sample_rate / len(y)
    expected = float(image_row_frequencies(cfg)[bright_row])
    # Resolution is sr/N. With sr=22050, N≈4000 the bin width ≈ 5 Hz.
    assert abs(peak_freq - expected) < 30.0, (
        f"expected peak near {expected:.1f} Hz, got {peak_freq:.1f} Hz"
    )


def test_additive_dispatched_via_image_to_waveform() -> None:
    """synth_mode='additive' on the public entry should call into additive.py."""
    cfg = _small_cfg()
    img = np.zeros((cfg.target_rows, cfg.target_cols), dtype=np.float32)
    img[10, :] = 1.0
    y_via_public = image_to_waveform(img, cfg)
    y_direct = image_to_waveform_additive(img, cfg)
    assert np.array_equal(y_via_public, y_direct)


def test_additive_deterministic_with_fixed_seed() -> None:
    cfg = _small_cfg()
    rng = np.random.default_rng(0)
    img = rng.uniform(0.0, 1.0, size=(cfg.target_rows, cfg.target_cols)).astype(np.float32)
    y1 = image_to_waveform_additive(img, cfg)
    y2 = image_to_waveform_additive(img, cfg)
    assert np.array_equal(y1, y2)


def test_additive_silence_image_produces_silence() -> None:
    cfg = _small_cfg()
    img = np.zeros((cfg.target_rows, cfg.target_cols), dtype=np.float32)
    y = image_to_waveform_additive(img, cfg)
    assert np.array_equal(y, np.zeros_like(y))


def test_additive_rejects_wrong_shape() -> None:
    cfg = _small_cfg()
    with pytest.raises(ValueError, match="shape"):
        image_to_waveform_additive(
            np.zeros((cfg.target_rows + 1, cfg.target_cols), dtype=np.float32), cfg
        )
