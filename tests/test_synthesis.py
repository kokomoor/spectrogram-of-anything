"""Tests for synthesis (architecture.md §7)."""

from __future__ import annotations

import numpy as np
import pytest

from spectrogram_of_anything.config import SynthesisConfig
from spectrogram_of_anything.synthesis import (
    expected_length,
    image_row_frequencies,
    image_to_waveform,
    normalize_peak,
    pixel_to_magnitude,
    resample_to_linear_bins,
)


def _small_cfg(**overrides) -> SynthesisConfig:
    """Tiny config — fast tests but identical pipeline shape."""
    base = SynthesisConfig().with_overrides(
        target_rows=32,
        target_cols=32,
        n_fft=512,
        hop_length=128,
        n_iter=8,
        sample_rate=22_050,
        freq_min_hz=100.0,
        freq_max_hz=8_000.0,
    )
    if overrides:
        return base.with_overrides(**overrides)
    return base


# ── §7.1 pixel → magnitude ────────────────────────────────────────────────

def testpixel_to_magnitude_at_three_known_points() -> None:
    cfg = _small_cfg()
    img = np.array([[0.0, 0.5, 1.0]], dtype=np.float32).reshape(1, 3)
    img = np.tile(img, (cfg.target_rows, cfg.target_cols // 3 + 1))[
        :, : cfg.target_cols
    ]
    out = pixel_to_magnitude(img, cfg)
    # p=1 → 10^0 = 1.0; p=0 → 10^(-DR/20) = 10^-4 at DR=80; p=0.5 → 10^-2.
    assert np.isclose(out[0, 2], 1.0, atol=1e-6)
    assert np.isclose(out[0, 0], 10.0 ** -4, atol=1e-6)
    assert np.isclose(out[0, 1], 10.0 ** -2, atol=1e-6)


def testpixel_to_magnitude_clamps_out_of_range_pixels() -> None:
    cfg = _small_cfg()
    img = np.full((cfg.target_rows, cfg.target_cols), -0.5, dtype=np.float32)
    out = pixel_to_magnitude(img, cfg)
    # -0.5 clipped to 0 → magnitude = 10^(-DR/20).
    assert np.allclose(out, 10.0 ** -4, atol=1e-6)


def test_magnitude_floor_engages_only_when_needed() -> None:
    # With DR=200, formula min = 10^-10, BELOW the default floor 1e-8.
    cfg = _small_cfg(dynamic_range_db=200.0)
    img = np.zeros((cfg.target_rows, cfg.target_cols), dtype=np.float32)
    out = pixel_to_magnitude(img, cfg)
    assert np.allclose(out, 1e-8, atol=1e-12)


# ── §7.2 row → bin mapping ────────────────────────────────────────────────

def testimage_row_frequencies_log2_endpoints() -> None:
    cfg = _small_cfg()
    f = image_row_frequencies(cfg)
    assert f[0] == pytest.approx(cfg.freq_min_hz)
    assert f[-1] == pytest.approx(cfg.freq_max_hz)
    # Strictly increasing.
    assert (np.diff(f) > 0).all()


def testimage_row_frequencies_linear_endpoints() -> None:
    cfg = _small_cfg(freq_scale="linear")
    f = image_row_frequencies(cfg)
    assert f[0] == pytest.approx(cfg.freq_min_hz)
    assert f[-1] == pytest.approx(cfg.freq_max_hz)


def testimage_row_frequencies_mel_endpoints() -> None:
    cfg = _small_cfg(freq_scale="mel")
    f = image_row_frequencies(cfg)
    assert f[0] == pytest.approx(cfg.freq_min_hz)
    assert f[-1] == pytest.approx(cfg.freq_max_hz)


def test_resample_preserves_dc_and_top_two_bins_at_floor() -> None:
    cfg = _small_cfg()
    img = np.full((cfg.target_rows, cfg.target_cols), 1.0, dtype=np.float32)
    mag_img = pixel_to_magnitude(img, cfg)
    out = resample_to_linear_bins(mag_img, cfg)
    floor = np.float32(cfg.magnitude_floor)
    assert np.all(out[0, :] == floor)
    assert np.all(out[-1, :] == floor)
    assert np.all(out[-2, :] == floor)


def test_resample_active_band_carries_signal() -> None:
    cfg = _small_cfg()
    img = np.full((cfg.target_rows, cfg.target_cols), 1.0, dtype=np.float32)
    mag_img = pixel_to_magnitude(img, cfg)
    out = resample_to_linear_bins(mag_img, cfg)
    # At least one active interior bin should carry full magnitude (≈1.0).
    interior = out[1:-2, :]
    assert np.isclose(interior.max(), 1.0, atol=1e-3)


def test_resample_bins_outside_image_band_stay_at_floor() -> None:
    cfg = _small_cfg(freq_min_hz=2_000.0, freq_max_hz=4_000.0)
    img = np.full((cfg.target_rows, cfg.target_cols), 1.0, dtype=np.float32)
    mag_img = pixel_to_magnitude(img, cfg)
    out = resample_to_linear_bins(mag_img, cfg)
    n_freqs = cfg.n_fft // 2 + 1
    f_lin = np.arange(n_freqs) * cfg.sample_rate / cfg.n_fft
    below = (f_lin < cfg.freq_min_hz) & (np.arange(n_freqs) >= 1)
    above = (f_lin > cfg.freq_max_hz) & (np.arange(n_freqs) <= n_freqs - 3)
    floor = np.float32(cfg.magnitude_floor)
    assert np.all(out[below, :] == floor)
    assert np.all(out[above, :] == floor)


# ── §7.3 waveform length contract ─────────────────────────────────────────

def test_waveform_length_matches_expected() -> None:
    cfg = _small_cfg()
    img = np.full((cfg.target_rows, cfg.target_cols), 0.7, dtype=np.float32)
    y = image_to_waveform(img, cfg)
    assert y.shape == (expected_length(cfg),)
    assert y.dtype == np.float32


def test_random_phase_mode_runs_and_lengths_match() -> None:
    cfg = _small_cfg(synth_mode="random_phase")
    img = np.full((cfg.target_rows, cfg.target_cols), 0.7, dtype=np.float32)
    y = image_to_waveform(img, cfg)
    assert y.shape == (expected_length(cfg),)
    assert y.dtype == np.float32


# ── Determinism ───────────────────────────────────────────────────────────

def test_griffin_lim_deterministic_with_fixed_seed() -> None:
    cfg = _small_cfg()
    rng = np.random.default_rng(0)
    img = rng.uniform(0.0, 1.0, size=(cfg.target_rows, cfg.target_cols)).astype(np.float32)
    y1 = image_to_waveform(img, cfg)
    y2 = image_to_waveform(img, cfg)
    assert np.array_equal(y1, y2)


def test_random_phase_deterministic_with_fixed_seed() -> None:
    cfg = _small_cfg(synth_mode="random_phase")
    rng = np.random.default_rng(0)
    img = rng.uniform(0.0, 1.0, size=(cfg.target_rows, cfg.target_cols)).astype(np.float32)
    y1 = image_to_waveform(img, cfg)
    y2 = image_to_waveform(img, cfg)
    assert np.array_equal(y1, y2)


# ── §7.4 normalization ────────────────────────────────────────────────────

def testnormalize_peak_hits_target() -> None:
    cfg = _small_cfg()
    y = np.array([0.0, 0.25, -0.5, 0.5], dtype=np.float32)
    out = normalize_peak(y, cfg)
    target = 10.0 ** (cfg.peak_dbfs / 20.0)
    assert np.isclose(np.max(np.abs(out)), target, atol=1e-6)


def testnormalize_peak_handles_silence() -> None:
    cfg = _small_cfg()
    y = np.zeros(16, dtype=np.float32)
    out = normalize_peak(y, cfg)
    assert np.array_equal(out, y)


def test_full_pipeline_peak_within_target() -> None:
    cfg = _small_cfg()
    rng = np.random.default_rng(1)
    img = rng.uniform(0.3, 1.0, size=(cfg.target_rows, cfg.target_cols)).astype(np.float32)
    y = image_to_waveform(img, cfg)
    target = 10.0 ** (cfg.peak_dbfs / 20.0)
    assert np.isclose(np.max(np.abs(y)), target, atol=1e-5)


# ── Validation ────────────────────────────────────────────────────────────

def test_image_to_waveform_rejects_wrong_shape() -> None:
    cfg = _small_cfg()
    bad = np.zeros((cfg.target_rows + 1, cfg.target_cols), dtype=np.float32)
    with pytest.raises(ValueError, match="shape"):
        image_to_waveform(bad, cfg)


def test_image_to_waveform_rejects_wrong_dtype() -> None:
    cfg = _small_cfg()
    bad = np.zeros((cfg.target_rows, cfg.target_cols), dtype=np.float64)
    with pytest.raises(ValueError, match="float32"):
        image_to_waveform(bad, cfg)
