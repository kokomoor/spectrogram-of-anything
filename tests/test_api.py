"""Tests for the public synthesize() entry (architecture.md §4)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from spectrogram_of_anything import (
    SynthesisConfig,
    SynthesisResult,
    synthesize,
)


def _fast_cfg() -> SynthesisConfig:
    return SynthesisConfig().with_overrides(
        target_rows=32,
        target_cols=32,
        n_fft=512,
        hop_length=128,
        n_iter=4,
        freq_min_hz=100.0,
        freq_max_hz=8_000.0,
    )


def test_synthesize_end_to_end_writes_wav_and_spec(
    gray_8x8_path: Path, tmp_path: Path
) -> None:
    cfg = _fast_cfg()
    wav = tmp_path / "out.wav"
    spec = tmp_path / "out.spec.png"
    result = synthesize(gray_8x8_path, wav, spec, config=cfg)

    assert isinstance(result, SynthesisResult)
    assert result.wav_path == wav and wav.exists()
    assert result.spec_path == spec and spec.exists()
    assert isinstance(result.similarity, float)
    assert -1.0 <= result.similarity <= 1.0
    assert result.waveform.dtype == np.float32
    assert result.sample_rate == cfg.sample_rate


def test_synthesize_no_spec_returns_none_for_spec_and_similarity(
    gray_8x8_path: Path, tmp_path: Path
) -> None:
    cfg = _fast_cfg()
    wav = tmp_path / "out.wav"
    result = synthesize(gray_8x8_path, wav, spec_path=None, config=cfg)
    assert result.spec_path is None
    assert result.similarity is None
    assert wav.exists()


def test_synthesize_compute_similarity_false_skips_score(
    gray_8x8_path: Path, tmp_path: Path
) -> None:
    cfg = _fast_cfg().with_overrides(compute_similarity=False)
    wav = tmp_path / "out.wav"
    spec = tmp_path / "out.spec.png"
    result = synthesize(gray_8x8_path, wav, spec, config=cfg)
    assert result.spec_path == spec and spec.exists()
    assert result.similarity is None
