"""Render a verification spectrogram from the synthesized waveform and
score how closely it matches the input image.

The matplotlib backend is forced to ``Agg`` at import time so this
works headlessly (CI, subprocesses, no DISPLAY).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Union

import matplotlib

matplotlib.use("Agg")  # headless; must precede the pyplot import below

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


@dataclass(frozen=True)
class _Theme:
    figure_bg: str
    axes_bg: str
    fg: str
    title_color: str
    subtitle_color: str
    cmap_default: str


_THEMES = {
    "light": _Theme(
        figure_bg="#ffffff",
        axes_bg="#ffffff",
        fg="#222222",
        title_color="#111111",
        subtitle_color="#555555",
        cmap_default="magma",
    ),
    "dark": _Theme(
        figure_bg="#0b0d12",
        axes_bg="#0b0d12",
        fg="#cfd2d6",
        title_color="#f1e9da",
        subtitle_color="#9aa0a6",
        cmap_default="inferno",
    ),
}


@dataclass(frozen=True)
class _Layout:
    figsize: tuple[float, float]
    title_fontsize: float
    subtitle_fontsize: float
    label_fontsize: float
    tick_fontsize: float
    show_colorbar: bool
    # (left, right, bottom, top) as fractions of the figure, passed to
    # ``Figure.subplots_adjust``. Anything outside this rectangle is
    # deliberate negative space (the headshot zone in banner mode).
    margins: tuple[float, float, float, float]


_LAYOUTS = {
    # Roughly 8x5 inches @ 150 dpi -> 1200x750 px. Title sits in the top 14%.
    "standard": _Layout(
        figsize=(8.0, 5.0),
        title_fontsize=16.0,
        subtitle_fontsize=10.0,
        label_fontsize=10.0,
        tick_fontsize=9.0,
        show_colorbar=True,
        margins=(0.07, 0.96, 0.13, 0.86),
    ),
    # LinkedIn banner: 1584x396 px -> 10.56x2.64 inches @ 150 dpi
    # (LinkedIn's exact display size, so the upload is never cropped).
    # The generous 32%/507 px left margin reserves a clean rectangle for
    # the profile-photo circle (~250 px @ x=65 to 315) and pulls the
    # spectrogram axes to a less squashed ~3.5:1 aspect. The dark theme
    # makes the negative space read as intentional.
    "linkedin_banner": _Layout(
        figsize=(10.56, 2.64),
        title_fontsize=15.0,
        subtitle_fontsize=9.0,
        label_fontsize=8.5,
        tick_fontsize=7.5,
        show_colorbar=False,
        margins=(0.32, 0.97, 0.20, 0.78),
    ),
}


def render_spectrogram(
    y: np.ndarray, config: SynthesisConfig, out_path: PathLike
) -> np.ndarray:
    """Render the verification spectrogram and return the dB-magnitude array.

    Returning the array lets ``similarity_score`` reuse it without
    recomputing the STFT.
    """
    if y.ndim != 1:
        raise ValueError(f"render_spectrogram expects mono audio; got {y.shape}")

    theme = _THEMES[config.verify_theme]
    layout = _LAYOUTS[config.verify_layout]
    # ``verify_cmap == "magma"`` is the dataclass default. Treat that as
    # "follow the theme"; any other value the user explicitly passed wins.
    cmap = (
        config.verify_cmap
        if config.verify_cmap and config.verify_cmap != "magma"
        else theme.cmap_default
    )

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

    fig, ax = plt.subplots(figsize=layout.figsize, facecolor=theme.figure_bg)
    ax.set_facecolor(theme.axes_bg)

    img = librosa.display.specshow(
        s_db,
        sr=config.sample_rate,
        hop_length=config.hop_length,
        x_axis="time",
        y_axis="log",
        fmin=config.freq_min_hz,
        fmax=config.freq_max_hz,
        cmap=cmap,
        ax=ax,
    )

    if layout.show_colorbar:
        cbar = fig.colorbar(img, ax=ax, format="%+2.0f dB")
        cbar.ax.tick_params(colors=theme.fg, labelsize=layout.tick_fontsize)
        cbar.outline.set_edgecolor(theme.fg)

    # axis cosmetics: labels, ticks, and spines all follow the theme
    ax.tick_params(colors=theme.fg, labelsize=layout.tick_fontsize)
    ax.xaxis.label.set_color(theme.fg)
    ax.yaxis.label.set_color(theme.fg)
    ax.xaxis.label.set_fontsize(layout.label_fontsize)
    ax.yaxis.label.set_fontsize(layout.label_fontsize)
    for spine in ax.spines.values():
        spine.set_edgecolor(theme.fg)

    # Two-line title (custom title plus repo subtitle), placed in the
    # top margin and centered over the axes (not the canvas) so it stays
    # tied to the spectrogram even when the layout reserves a large left
    # margin for banner-mode headshot clearance.
    left, right, bottom, top = layout.margins
    title_x = (left + right) / 2.0
    band = 1.0 - top                      # height of the title band
    title_y = top + band * 0.65
    subtitle_y = top + band * 0.25
    if config.verify_title:
        fig.text(
            title_x, title_y, config.verify_title,
            ha="center", va="center",
            fontsize=layout.title_fontsize,
            color=theme.title_color, weight="bold",
        )
    if config.verify_subtitle:
        fig.text(
            title_x, subtitle_y, config.verify_subtitle,
            ha="center", va="center",
            fontsize=layout.subtitle_fontsize,
            color=theme.subtitle_color, style="italic",
        )

    # Reserve title-band and side margins; do NOT call tight_layout, it
    # would clobber the deliberate left clearance in banner mode.
    fig.subplots_adjust(left=left, right=right, bottom=bottom, top=top)
    fig.savefig(
        str(out_path),
        dpi=config.verify_dpi,
        facecolor=theme.figure_bg,
        edgecolor="none",
    )
    plt.close(fig)

    return s_db


def similarity_score(
    image: np.ndarray,
    spectrogram_db: np.ndarray,
    config: SynthesisConfig,
    metric: Metric = "auto",
) -> float:
    """Numeric similarity between the input image and the verification STFT.

    Resamples ``spectrogram_db`` onto the same ``(target_rows,
    target_cols)`` grid the image lives on, normalizes both to [0, 1],
    then returns either Pearson correlation (no extra dependency) or
    SSIM (if scikit-image is available).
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
    """Min-max normalize to [0, 1] as float32. Flat input goes to zeros."""
    a = arr.astype(np.float32, copy=False)
    lo = float(a.min())
    hi = float(a.max())
    if hi - lo < 1e-12:
        return np.zeros_like(a)
    return (a - lo) / (hi - lo)


def _resample_db_to_image_grid(
    spectrogram_db: np.ndarray, config: SynthesisConfig
) -> np.ndarray:
    """Resample linear FFT bins onto log/mel/linear image rows.

    The time axis is collapsed by uniform binning into ``target_cols``
    slots. The frequency axis uses the same row-frequency helper as
    synthesis so the mapping stays single-source.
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

    # collapse time axis to target_cols by averaging contiguous frames
    if n_frames >= config.target_cols:
        edges = np.linspace(0, n_frames, config.target_cols + 1, dtype=int)
        cols = np.empty((s_band.shape[0], config.target_cols), dtype=np.float32)
        for c in range(config.target_cols):
            lo, hi = edges[c], max(edges[c + 1], edges[c] + 1)
            cols[:, c] = s_band[:, lo:hi].mean(axis=1)
    else:
        # n_frames < target_cols: nearest-neighbour stretch
        idx = np.linspace(0, n_frames - 1, config.target_cols).round().astype(int)
        cols = s_band[:, idx].astype(np.float32)

    if f_band.size == 0:
        return np.zeros((config.target_rows, config.target_cols), dtype=np.float32)

    # vectorized: locate every target row's bracketing band-bin in one pass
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

    # pin out-of-band targets to the nearest band edge
    below = x_img <= f_band[0]
    above = x_img >= f_band[-1]
    if below.any():
        out[below, :] = cols[0, :]
    if above.any():
        out[above, :] = cols[-1, :]
    return out
