"""Image-to-waveform synthesis.

Pixel intensity is mapped to magnitude on a dB curve, the resulting
target spectrogram is resampled from the perceptual frequency axis
onto the linear FFT grid, phase is recovered with Griffin-Lim (or
random for the cheap "preview" mode), and the waveform comes out of
the inverse STFT before being peak-normalized.

Stages are pure functions (numpy in, numpy out). ``image_to_waveform``
is the public entry. ``image_row_frequencies``, ``expected_length``,
``pixel_to_magnitude``, ``resample_to_linear_bins``, and
``normalize_peak`` are also exported so ``verify`` and ``additive``
can reuse them.
"""

from __future__ import annotations

from typing import Final

import librosa
import numpy as np
import scipy.signal

from .config import SynthesisConfig

_HTK_MEL_BREAK: Final[float] = 700.0
_HTK_MEL_SCALE: Final[float] = 2595.0


def image_to_waveform(image: np.ndarray, config: SynthesisConfig) -> np.ndarray:
    """Convert a preprocessed image to a mono float32 waveform in [-1, 1]."""
    _validate_image(image, config)

    if config.synth_mode == "additive":
        from . import additive

        return additive.image_to_waveform_additive(image, config)

    magnitude_img = pixel_to_magnitude(image, config)
    magnitude_lin = resample_to_linear_bins(magnitude_img, config)
    waveform = _phase_recover_and_istft(magnitude_lin, config)
    return normalize_peak(waveform, config)


def _validate_image(image: np.ndarray, config: SynthesisConfig) -> None:
    if image.ndim != 2:
        raise ValueError(
            f"image_to_waveform expects a 2-D array; got shape {image.shape}"
        )
    if image.shape != (config.target_rows, config.target_cols):
        raise ValueError(
            f"image shape {image.shape} does not match config "
            f"(target_rows, target_cols) = "
            f"({config.target_rows}, {config.target_cols}). Run "
            f"preprocess_image first."
        )
    if image.dtype != np.float32:
        raise ValueError(
            f"image dtype must be float32; got {image.dtype}"
        )


def pixel_to_magnitude(image: np.ndarray, config: SynthesisConfig) -> np.ndarray:
    """Map pixel intensity to linear magnitude on a dB curve."""
    p_clipped = np.clip(image, 0.0, 1.0).astype(np.float32)
    m_raw = np.float32(10.0) ** (
        np.float32(config.dynamic_range_db) * (p_clipped - np.float32(1.0)) / np.float32(20.0)
    )
    return np.maximum(m_raw, np.float32(config.magnitude_floor))


def image_row_frequencies(config: SynthesisConfig) -> np.ndarray:
    """Return ``(target_rows,)`` frequencies (Hz) at which each image
    row sits, ordered low to high to match preprocess_image's flip
    convention. Shared with verify and additive so the mapping is
    single-source.
    """
    n = config.target_rows
    f_min = float(config.freq_min_hz)
    f_max = float(config.freq_max_hz)
    if config.freq_scale == "log2":
        # geometric spacing in Hz between f_min and f_max
        return np.geomspace(f_min, f_max, n).astype(np.float64)
    if config.freq_scale == "linear":
        return np.linspace(f_min, f_max, n).astype(np.float64)
    if config.freq_scale == "mel":
        m_min = _HTK_MEL_SCALE * np.log10(1.0 + f_min / _HTK_MEL_BREAK)
        m_max = _HTK_MEL_SCALE * np.log10(1.0 + f_max / _HTK_MEL_BREAK)
        mels = np.linspace(m_min, m_max, n)
        return _HTK_MEL_BREAK * (10.0 ** (mels / _HTK_MEL_SCALE) - 1.0)
    raise ValueError(f"unknown freq_scale {config.freq_scale!r}")


def resample_to_linear_bins(
    magnitude_img: np.ndarray, config: SynthesisConfig
) -> np.ndarray:
    """Project the perceptual-axis image onto the linear FFT grid.

    Direct interpolation in log-magnitude-frequency space, vectorized
    across time. The DC bin and the top two Nyquist bins stay at the
    magnitude floor to avoid DC offset and Nyquist ringing.
    """
    n_freqs = config.n_fft // 2 + 1
    f_lin = np.arange(n_freqs, dtype=np.float64) * config.sample_rate / config.n_fft
    f_img = image_row_frequencies(config)

    floor = np.float32(config.magnitude_floor)
    out = np.full((n_freqs, config.target_cols), floor, dtype=np.float32)

    k_lo = 1                           # skip DC
    k_hi = n_freqs - 2                 # leave 2-bin headroom below Nyquist
    f_active = f_lin[k_lo : k_hi + 1]

    # active iff the linear bin frequency falls inside the image's [f_min, f_max]
    in_band = (f_active >= f_img[0]) & (f_active <= f_img[-1])
    if not in_band.any():
        return out

    bin_indices = np.where(in_band)[0] + k_lo
    f_target = f_active[in_band]

    # interpolate position on the configured perceptual axis: log-Hz for
    # log2, Hz for linear, mel for mel
    if config.freq_scale == "log2":
        x_target = np.log(f_target)
        x_img = np.log(f_img)
    elif config.freq_scale == "linear":
        x_target = f_target
        x_img = f_img
    elif config.freq_scale == "mel":
        x_target = _HTK_MEL_SCALE * np.log10(1.0 + f_target / _HTK_MEL_BREAK)
        x_img = _HTK_MEL_SCALE * np.log10(1.0 + f_img / _HTK_MEL_BREAK)
    else:  # unreachable: image_row_frequencies already validated
        raise ValueError(f"unknown freq_scale {config.freq_scale!r}")

    # searchsorted gives r+1 such that x_img[r] <= x_target < x_img[r+1]
    upper = np.searchsorted(x_img, x_target, side="right")
    upper = np.clip(upper, 1, len(x_img) - 1)
    lower = upper - 1

    span = x_img[upper] - x_img[lower]
    # span is positive by construction (strict monotonicity); guard
    # against zero in case of pathological upstream configs
    span = np.where(span == 0, 1.0, span)
    t = ((x_target - x_img[lower]) / span).astype(np.float32)

    interp = (
        (1.0 - t)[:, None] * magnitude_img[lower, :]
        + t[:, None] * magnitude_img[upper, :]
    ).astype(np.float32)

    out[bin_indices, :] = np.maximum(interp, floor)
    return out


def expected_length(config: SynthesisConfig) -> int:
    """``length`` argument that yields exactly target_cols frames on
    round-trip with center=True. Verified empirically.
    """
    return int(config.hop_length) * (int(config.target_cols) - 1)


def _phase_recover_and_istft(
    magnitude_lin: np.ndarray, config: SynthesisConfig
) -> np.ndarray:
    """Dispatch on ``synth_mode`` and return a float32 waveform."""
    n_samples = expected_length(config)

    if config.synth_mode == "griffin_lim":
        y = librosa.griffinlim(
            S=magnitude_lin,
            n_iter=config.n_iter,
            hop_length=config.hop_length,
            win_length=config.n_fft,
            n_fft=config.n_fft,
            window=config.window,
            center=True,
            momentum=config.momentum,
            init="random",
            random_state=config.random_seed,
            length=n_samples,
        )
        return y.astype(np.float32, copy=False)

    if config.synth_mode == "random_phase":
        rng = np.random.default_rng(config.random_seed)
        phase = rng.uniform(-np.pi, np.pi, size=magnitude_lin.shape).astype(np.float32)
        s_init = magnitude_lin.astype(np.complex64) * np.exp(1j * phase).astype(np.complex64)
        _, y = scipy.signal.istft(
            s_init,
            fs=config.sample_rate,
            window=config.window,
            nperseg=config.n_fft,
            noverlap=config.n_fft - config.hop_length,
            nfft=config.n_fft,
            input_onesided=True,
            boundary=True,
        )
        # SciPy's ISTFT is centered; trim to the contract length.
        return np.asarray(y[:n_samples], dtype=np.float32)

    raise ValueError(f"unsupported synth_mode {config.synth_mode!r}")


def normalize_peak(y: np.ndarray, config: SynthesisConfig) -> np.ndarray:
    """Peak-normalize so max|y| sits at ``10**(peak_dbfs/20)``."""
    target = float(10.0 ** (config.peak_dbfs / 20.0))
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    if peak == 0.0:
        return y.astype(np.float32, copy=False)
    return (y * (target / peak)).astype(np.float32)
