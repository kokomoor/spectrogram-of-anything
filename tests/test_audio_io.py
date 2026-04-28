"""Tests for audio_io (architecture.md §8)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile

from spectrogram_of_anything.audio_io import write_wav
from spectrogram_of_anything.config import SynthesisConfig


def _signal(n: int = 4096) -> np.ndarray:
    t = np.arange(n) / 22_050.0
    return (0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)


def test_round_trip_pcm16_within_one_quantum(tmp_path: Path) -> None:
    cfg = SynthesisConfig().with_overrides(bit_depth="PCM_16")
    y = _signal()
    out = tmp_path / "pcm16.wav"
    write_wav(out, y, cfg)
    y2, sr = soundfile.read(out, dtype="float32")
    assert sr == cfg.sample_rate
    # PCM_16 step size is 1/32768. Allow exactly one quantum of error.
    assert np.max(np.abs(y - y2)) <= 1.0 / 32_767.0


def test_round_trip_float_is_bit_exact(tmp_path: Path) -> None:
    cfg = SynthesisConfig().with_overrides(bit_depth="FLOAT")
    y = _signal()
    out = tmp_path / "float.wav"
    write_wav(out, y, cfg)
    y2, sr = soundfile.read(out, dtype="float32")
    assert sr == cfg.sample_rate
    assert np.array_equal(y, y2)


def test_write_wav_rejects_non_mono(tmp_path: Path) -> None:
    cfg = SynthesisConfig()
    y = np.zeros((4096, 2), dtype=np.float32)
    with pytest.raises(ValueError, match="mono"):
        write_wav(tmp_path / "stereo.wav", y, cfg)
