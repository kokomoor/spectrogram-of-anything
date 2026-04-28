"""WAV write (architecture.md §8). Single function, no surprise behavior."""

from __future__ import annotations

from pathlib import Path
from typing import Final, Union

import numpy as np
import soundfile

from .config import SynthesisConfig

PathLike = Union[str, Path]

_BIT_DEPTH_TO_SUBTYPE: Final[dict[str, str]] = {
    "PCM_16": "PCM_16",
    "FLOAT": "FLOAT",
}


def write_wav(path: PathLike, y: np.ndarray, config: SynthesisConfig) -> None:
    """Write `y` to `path` using the configured bit depth."""
    if y.ndim != 1:
        raise ValueError(f"write_wav expects mono (1-D) audio; got shape {y.shape}")
    subtype = _BIT_DEPTH_TO_SUBTYPE[config.bit_depth]
    soundfile.write(str(path), y, int(config.sample_rate), subtype=subtype)
