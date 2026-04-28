"""Waveform → verification spectrogram PNG + similarity score
(architecture.md §9).

Headless matplotlib backend is forced at import time so this works in CI
and in subprocesses without a display.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Union

import matplotlib

matplotlib.use("Agg")  # headless; must precede pyplot import

import librosa
import librosa.display  # noqa: F401  (registers `specshow`)
import matplotlib.pyplot as plt
import numpy as np

from .config import SynthesisConfig
from .synthesis import image_row_frequencies

PathLike = Union[str, Path]
Metric = Literal["auto", "pearson", "ssim"]

_HTK_MEL_BREAK = 700.0
_HTK_MEL_SCALE = 2595.0


def render_spectrogram(
    y: np.ndarray, config: SynthesisConfig, out_path: PathLike
) -> np.ndarray:
    """Render the verification spectrogram and return the dB-magnitude array.

    Returning the array lets `similarity_score` reuse it without recomputing
    the STFT (architecture.md §9.1 step 5).
    """
    if y.ndim != 1:
        raise ValueError(f"render_spectrogram expects mono audio; got {y.shape}")

    stft = librosa.stft(
        y,
        n_fft=config.n_fft,
        hop_length=config.hop_length,
        win_length=config.n_fft,
        window=config.window,
        center=True,
    )
    s_db = librosa.amplitude_to_db(
        np.abs(stft), ref=np.max, top_db=config.dynamic_range_db
    )

    fig, ax = plt.subplots(figsize=(8, 5))
    img = librosa.display.specshow(
        s_db,
        sr=config.sample_rate,
        hop_length=config.hop_length,
        x_axis="time",
        y_axis="log",
        fmin=config.freq_min_hz,
        fmax=config.freq_max_hz,
        cmap=config.verify_cmap,
        ax=ax,
    )
    fig.colorbar(img, ax=ax, format="%+2.0f dB")
    ax.set_title("Verification spectrogram")
    fig.tight_layout()
    fig.savefig(str(out_path), dpi=config.verify_dpi)
    plt.close(fig)

    return s_db


def similarity_score(
    image: np.ndarray,
    spectrogram_db: np.ndarray,
    config: SynthesisConfig,
    metric: Metric = "auto",
) -> float:
    """Numeric similarity between the input image and the verification STFT.

    Resamples `spectrogram_db` onto the same `(target_rows, target_cols)`
    grid the image lives on, normalizes both to [0, 1], then returns either
    Pearson correlation (no extra dep) or SSIM (if scikit-image present).
    """
    if image.shape != (config.target_rows, config.target_cols):
        raise ValueError(
            f"image shape {image.shape} does not match config "
            f"(target_rows, target_cols)"
        )

    resampled = _resample_db_to_image_grid(spectrogram_db, config)

    image_norm = _to_unit(image)
    spec_norm = _to_unit(resampled)

    chosen = metric
    if chosen == "auto":
        try:
            import skimage.metrics  # noqa: F401

            chosen = "ssim"
        except ImportError:
            chosen = "pearson"

    if chosen == "pearson":
        a = image_norm.ravel().astype(np.float64)
        b = spec_norm.ravel().astype(np.float64)
        a -= a.mean()
        b -= b.mean()
        denom = float(np.sqrt((a * a).sum()) * np.sqrt((b * b).sum()))
        if denom == 0.0:
            return 0.0
        return float((a * b).sum() / denom)

    if chosen == "ssim":
        from skimage.metrics import structural_similarity as ssim

        return float(
            ssim(image_norm, spec_norm, data_range=1.0)
        )

    raise ValueError(f"unknown metric {metric!r}")


def _to_unit(arr: np.ndarray) -> np.ndarray:
    """Min-max normalize to [0, 1] as float32. Flat input → all zeros."""
    a = arr.astype(np.float32, copy=False)
    lo = float(a.min())
    hi = float(a.max())
    if hi - lo < 1e-12:
        return np.zeros_like(a)
    return (a - lo) / (hi - lo)


def _resample_db_to_image_grid(
    spectrogram_db: np.ndarray, config: SynthesisConfig
) -> np.ndarray:
    """Linear FFT bins → log/mel/linear image rows (forward direction of §7.2).

    Time axis is collapsed via uniform binning into `target_cols` slots.
    Frequency axis uses the same row-frequency helper used by synthesis to
    keep the bin mapping single-source.
    """
    n_freqs, n_frames = spectrogram_db.shape
    if n_freqs != config.n_fft // 2 + 1:
        raise ValueError(
            f"spectrogram has {n_freqs} freq bins; expected "
            f"{config.n_fft // 2 + 1} for n_fft={config.n_fft}"
        )

    f_lin = np.arange(n_freqs, dtype=np.float64) * config.sample_rate / config.n_fft
    f_img = image_row_frequencies(config)

    if config.freq_scale == "log2":
        x_lin = np.where(f_lin > 0, np.log(np.maximum(f_lin, 1e-12)), -np.inf)
        x_img = np.log(f_img)
    elif config.freq_scale == "linear":
        x_lin = f_lin
        x_img = f_img
    elif config.freq_scale == "mel":
        x_lin = _HTK_MEL_SCALE * np.log10(1.0 + np.maximum(f_lin, 0.0) / _HTK_MEL_BREAK)
        x_img = _HTK_MEL_SCALE * np.log10(1.0 + f_img / _HTK_MEL_BREAK)
    else:
        raise ValueError(f"unknown freq_scale {config.freq_scale!r}")

    band_mask = (f_lin >= config.freq_min_hz) & (f_lin <= config.freq_max_hz)
    f_band = x_lin[band_mask]
    s_band = spectrogram_db[band_mask, :]

    # Collapse time axis to target_cols by averaging contiguous frames.
    if n_frames >= config.target_cols:
        edges = np.linspace(0, n_frames, config.target_cols + 1, dtype=int)
        cols = np.empty((s_band.shape[0], config.target_cols), dtype=np.float32)
        for c in range(config.target_cols):
            lo, hi = edges[c], max(edges[c + 1], edges[c] + 1)
            cols[:, c] = s_band[:, lo:hi].mean(axis=1)
    else:
        # n_frames < target_cols: nearest-neighbour stretch.
        idx = np.linspace(0, n_frames - 1, config.target_cols).round().astype(int)
        cols = s_band[:, idx].astype(np.float32)

    if f_band.size == 0:
        return np.zeros((config.target_rows, config.target_cols), dtype=np.float32)

    # Vectorized: locate every target row's bracketing band-bin in one pass.
    upper = np.searchsorted(f_band, x_img, side="right")
    upper = np.clip(upper, 1, len(f_band) - 1)
    lower = upper - 1
    span = f_band[upper] - f_band[lower]
    span = np.where(span == 0, 1.0, span)
    t = ((x_img - f_band[lower]) / span).astype(np.float32)

    out = (
        (1.0 - t)[:, None] * cols[lower, :]
        + t[:, None] * cols[upper, :]
    ).astype(np.float32)

    # Pin out-of-band targets to the nearest band edge.
    below = x_img <= f_band[0]
    above = x_img >= f_band[-1]
    if below.any():
        out[below, :] = cols[0, :]
    if above.any():
        out[above, :] = cols[-1, :]
    return out
