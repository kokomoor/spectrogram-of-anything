"""Additive sinusoidal synthesis (architecture.md §10).

Per-row sine oscillators at the row's image-frequency, amplitude-modulated
by the row's pixel envelope. Vectorized — no nested Python loops.
"""

from __future__ import annotations

import numpy as np

from .config import SynthesisConfig
from .synthesis import expected_length, image_row_frequencies, normalize_peak


def image_to_waveform_additive(
    image: np.ndarray, config: SynthesisConfig
) -> np.ndarray:
    """Sum of `target_rows` sinusoids whose amplitudes track each image row.

    Mirrors `image_to_waveform` (synthesis.py): same dtype contract, same
    output length, peak-normalized to `peak_dbfs`. Per-row phase is drawn
    from a seeded RNG so identical inputs produce identical outputs.
    """
    if image.ndim != 2 or image.shape != (config.target_rows, config.target_cols):
        raise ValueError(
            f"image_to_waveform_additive expects shape "
            f"({config.target_rows}, {config.target_cols}); got {image.shape}"
        )
    if image.dtype != np.float32:
        raise ValueError(
            f"image dtype must be float32; got {image.dtype}"
        )

    n_samples = expected_length(config)
    sr = float(config.sample_rate)
    if n_samples == 0:
        return np.zeros(0, dtype=np.float32)

    f_rows = image_row_frequencies(config).astype(np.float64)
    rng = np.random.default_rng(config.random_seed)
    phases = rng.uniform(0.0, 2.0 * np.pi, size=config.target_rows).astype(np.float64)

    # Time vector and per-row angular frequencies.
    n = np.arange(n_samples, dtype=np.float64)
    omega = (2.0 * np.pi * f_rows / sr)[:, None]            # (R, 1)
    sines = np.sin(omega * n[None, :] + phases[:, None])     # (R, N) float64

    # Per-row amplitude envelopes: linearly interpolate target_cols image
    # values up to n_samples positions. Vectorized via np.interp per row;
    # one Python loop over rows is acceptable (R is small) and avoids
    # building an O(R * N * cols) tensor.
    envelope_x = np.linspace(0.0, config.target_cols - 1, n_samples)
    src_x = np.arange(config.target_cols, dtype=np.float64)
    envelopes = np.empty((config.target_rows, n_samples), dtype=np.float64)
    for r in range(config.target_rows):
        envelopes[r, :] = np.interp(envelope_x, src_x, image[r, :].astype(np.float64))

    y = np.sum(envelopes * sines, axis=0).astype(np.float32)
    return normalize_peak(y, config)
