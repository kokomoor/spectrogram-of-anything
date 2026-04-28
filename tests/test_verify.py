"""Tests for verify."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from spectrogram_of_anything.config import SynthesisConfig
from spectrogram_of_anything.verify import render_spectrogram, similarity_score


def _small_cfg(**overrides) -> SynthesisConfig:
    base = SynthesisConfig().with_overrides(
        target_rows=32,
        target_cols=32,
        n_fft=512,
        hop_length=128,
        sample_rate=22_050,
        freq_min_hz=100.0,
        freq_max_hz=8_000.0,
    )
    if overrides:
        return base.with_overrides(**overrides)
    return base


def test_render_spectrogram_writes_file_and_returns_db_array(tmp_path: Path) -> None:
    cfg = _small_cfg()
    sr = cfg.sample_rate
    duration = 1.0
    t = np.arange(int(sr * duration)) / sr
    y = (0.5 * np.sin(2 * np.pi * 1_000 * t)).astype(np.float32)

    out_path = tmp_path / "spec.png"
    s_db = render_spectrogram(y, cfg, out_path)

    assert out_path.exists() and out_path.stat().st_size > 0
    assert s_db.shape[0] == cfg.n_fft // 2 + 1
    assert s_db.dtype == np.float32 or s_db.dtype == np.float64
    # Peak bin must be near 1 kHz: bin = round(f * n_fft / sr).
    peak_freq_bin = int(np.argmax(s_db.mean(axis=1)))
    expected = int(round(1_000 * cfg.n_fft / sr))
    assert abs(peak_freq_bin - expected) <= 1


def test_similarity_score_pearson_self_pair_is_high() -> None:
    """Sanity ceiling: a spectrogram authored from the same image must score
    near 1. Uses linear freq scale + a smooth gradient image so the bin
    resampling step approaches identity (otherwise log-axis resampling
    distortion caps it well below 1)."""
    cfg = _small_cfg(freq_scale="linear")
    # Smooth low-frequency content survives resampling almost intact.
    yy = np.linspace(0.1, 1.0, cfg.target_rows, dtype=np.float32)[:, None]
    xx = np.linspace(0.1, 1.0, cfg.target_cols, dtype=np.float32)[None, :]
    img = (yy * xx).astype(np.float32)

    from spectrogram_of_anything.synthesis import image_row_frequencies

    n_freqs = cfg.n_fft // 2 + 1
    f_lin = np.arange(n_freqs) * cfg.sample_rate / cfg.n_fft
    band = (f_lin >= cfg.freq_min_hz) & (f_lin <= cfg.freq_max_hz)
    f_img = image_row_frequencies(cfg)

    # Linear interp from image rows onto the linear FFT band-bins.
    spec_db = np.zeros((n_freqs, cfg.target_cols), dtype=np.float32)
    band_freqs = f_lin[band]
    for c in range(cfg.target_cols):
        spec_db[band, c] = np.interp(band_freqs, f_img, img[:, c])

    score = similarity_score(img, spec_db, cfg, metric="pearson")
    assert score >= 0.95


def test_similarity_score_pearson_correlated_pair_is_strong() -> None:
    """A spectrogram derived from the image (with realistic resampling
    distortion in log-frequency mode) must still correlate strongly."""
    cfg = _small_cfg()
    rng = np.random.default_rng(42)
    img = rng.uniform(0.1, 1.0, size=(cfg.target_rows, cfg.target_cols)).astype(np.float32)

    from spectrogram_of_anything.synthesis import image_row_frequencies

    n_freqs = cfg.n_fft // 2 + 1
    f_lin = np.arange(n_freqs) * cfg.sample_rate / cfg.n_fft
    band = (f_lin >= cfg.freq_min_hz) & (f_lin <= cfg.freq_max_hz)
    spec_db = np.zeros((n_freqs, cfg.target_cols), dtype=np.float32)
    f_img = image_row_frequencies(cfg)
    band_freqs = f_lin[band]
    rows = np.argmin(
        np.abs(np.log(band_freqs[:, None]) - np.log(f_img)[None, :]), axis=1
    )
    spec_db[band, :] = img[rows, :]

    score = similarity_score(img, spec_db, cfg, metric="pearson")
    assert score >= 0.7


def test_similarity_score_random_pair_is_low() -> None:
    cfg = _small_cfg()
    rng = np.random.default_rng(0)
    img = rng.uniform(0.0, 1.0, size=(cfg.target_rows, cfg.target_cols)).astype(np.float32)
    n_freqs = cfg.n_fft // 2 + 1
    noise = rng.uniform(-80, 0, size=(n_freqs, cfg.target_cols)).astype(np.float32)

    score = similarity_score(img, noise, cfg, metric="pearson")
    assert abs(score) < 0.3


def test_similarity_score_rejects_wrong_image_shape() -> None:
    cfg = _small_cfg()
    bad = np.zeros((cfg.target_rows + 1, cfg.target_cols), dtype=np.float32)
    spec = np.zeros((cfg.n_fft // 2 + 1, cfg.target_cols), dtype=np.float32)
    with pytest.raises(ValueError, match="shape"):
        similarity_score(bad, spec, cfg)


def test_similarity_score_rejects_wrong_freq_bin_count() -> None:
    cfg = _small_cfg()
    img = np.zeros((cfg.target_rows, cfg.target_cols), dtype=np.float32)
    bad = np.zeros((cfg.n_fft // 2, cfg.target_cols), dtype=np.float32)
    with pytest.raises(ValueError, match="freq bins"):
        similarity_score(img, bad, cfg)


def test_render_spectrogram_dark_theme_writes_dark_background(tmp_path: Path) -> None:
    """Smoke test: dark theme should produce a PNG whose mean pixel value
    sits in the lower half of the 0..255 range, i.e. mostly dark."""
    cfg = _small_cfg(verify_theme="dark")
    sr = cfg.sample_rate
    t = np.arange(int(sr * 0.5)) / sr
    y = (0.5 * np.sin(2 * np.pi * 1_000 * t)).astype(np.float32)

    out = tmp_path / "dark.png"
    render_spectrogram(y, cfg, out)
    assert out.exists() and out.stat().st_size > 0

    from PIL import Image
    arr = np.asarray(Image.open(out).convert("L"))
    assert arr.mean() < 128.0, f"dark theme image too bright: mean={arr.mean():.1f}"


def test_render_spectrogram_linkedin_banner_aspect_ratio(tmp_path: Path) -> None:
    """Banner layout should produce a clearly wide-and-short PNG (~4:1)."""
    cfg = _small_cfg(verify_layout="linkedin_banner")
    sr = cfg.sample_rate
    t = np.arange(int(sr * 0.5)) / sr
    y = (0.5 * np.sin(2 * np.pi * 1_000 * t)).astype(np.float32)

    out = tmp_path / "banner.png"
    render_spectrogram(y, cfg, out)
    from PIL import Image
    w, h = Image.open(out).size
    assert w / h > 3.0, f"banner aspect ratio {w}/{h} = {w/h:.2f} not wide enough"


def test_render_spectrogram_rejects_non_mono() -> None:
    cfg = _small_cfg()
    with pytest.raises(ValueError, match="mono"):
        render_spectrogram(np.zeros((1024, 2), dtype=np.float32), cfg, "/tmp/x.png")
