"""Public API for spectrogram-of-anything (architecture.md §4)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

import numpy as np

from .audio_io import write_wav
from .config import SynthesisConfig
from .image_io import load_image, preprocess_image
from .synthesis import image_to_waveform
from .verify import render_spectrogram, similarity_score

PathLike = Union[str, Path]


@dataclass(frozen=True)
class SynthesisResult:
    waveform: np.ndarray
    sample_rate: int
    wav_path: Path
    spec_path: Optional[Path]
    similarity: Optional[float]


def synthesize(
    image_path: PathLike,
    wav_path: PathLike,
    spec_path: Optional[PathLike] = None,
    config: Optional[SynthesisConfig] = None,
) -> SynthesisResult:
    """End-to-end: PNG in, WAV (+ optional verification PNG) out."""
    cfg = config or SynthesisConfig()
    raw = load_image(image_path)
    img = preprocess_image(raw, cfg)
    y = image_to_waveform(img, cfg)
    write_wav(wav_path, y, cfg)
    sim: Optional[float] = None
    spec_out: Optional[Path] = None
    if spec_path is not None:
        spec_out = Path(spec_path)
        spec_arr = render_spectrogram(y, cfg, spec_out)
        if cfg.compute_similarity:
            sim = similarity_score(img, spec_arr, cfg)
    return SynthesisResult(
        waveform=y,
        sample_rate=cfg.sample_rate,
        wav_path=Path(wav_path),
        spec_path=spec_out,
        similarity=sim,
    )


__all__ = [
    "SynthesisConfig",
    "SynthesisResult",
    "synthesize",
    "load_image",
    "preprocess_image",
    "image_to_waveform",
    "write_wav",
    "render_spectrogram",
    "similarity_score",
]
