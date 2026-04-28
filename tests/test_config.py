"""Tests for SynthesisConfig."""

import dataclasses

import pytest

from spectrogram_of_anything.config import SynthesisConfig


def test_defaults() -> None:
    cfg = SynthesisConfig()
    assert cfg.sample_rate == 22_050
    assert cfg.bit_depth == "PCM_16"
    assert cfg.peak_dbfs == -1.0
    assert cfg.n_fft == 2048
    assert cfg.hop_length == 512
    assert cfg.window == "hann"
    assert cfg.freq_min_hz == 50.0
    assert cfg.freq_max_hz == 11_000.0
    assert cfg.freq_scale == "log2"
    assert cfg.target_rows == 512
    assert cfg.target_cols == 512
    assert cfg.invert_intensity is False
    assert cfg.gamma == 1.0
    assert cfg.resample_filter == "LANCZOS"
    assert cfg.dynamic_range_db == 80.0
    assert cfg.magnitude_floor == 1e-8
    assert cfg.synth_mode == "griffin_lim"
    assert cfg.n_iter == 64
    assert cfg.momentum == 0.99
    assert cfg.random_seed == 1337
    assert cfg.verify_dpi == 150
    assert cfg.verify_cmap == "magma"
    assert cfg.compute_similarity is True


def test_frozen_dataclass_rejects_assignment() -> None:
    cfg = SynthesisConfig()
    with pytest.raises(dataclasses.FrozenInstanceError):
        cfg.sample_rate = 44_100  # type: ignore[misc]


def test_nola_assertion_catches_bad_window_hop_combo() -> None:
    # hop_length == n_fft means zero overlap; Hann window is NOT NOLA there.
    with pytest.raises(ValueError, match="NOLA"):
        SynthesisConfig(n_fft=2048, hop_length=2048)


def test_freq_max_above_nyquist_rejected() -> None:
    with pytest.raises(ValueError, match="Nyquist"):
        SynthesisConfig(sample_rate=22_050, freq_max_hz=20_000.0)


def test_freq_min_must_be_positive() -> None:
    with pytest.raises(ValueError, match="freq_min_hz"):
        SynthesisConfig(freq_min_hz=0.0)


def test_freq_min_must_be_less_than_max() -> None:
    with pytest.raises(ValueError, match="freq_min_hz"):
        SynthesisConfig(freq_min_hz=10_000.0, freq_max_hz=5_000.0)


def test_with_overrides_returns_new_instance_with_replacement() -> None:
    cfg = SynthesisConfig()
    cfg2 = cfg.with_overrides(sample_rate=44_100, n_iter=128)
    assert cfg.sample_rate == 22_050  # original untouched
    assert cfg2.sample_rate == 44_100
    assert cfg2.n_iter == 128
    assert cfg2.window == "hann"  # untouched fields preserved
    assert cfg is not cfg2


def test_new_render_fields_have_defaults() -> None:
    cfg = SynthesisConfig()
    assert cfg.verify_theme == "dark"
    assert cfg.verify_layout == "standard"
    assert cfg.verify_title == "spectrogram of anything"
    assert "github.com" in cfg.verify_subtitle


def test_invalid_theme_rejected() -> None:
    cfg = SynthesisConfig()
    with pytest.raises(ValueError):
        # frozen=True; we go through with_overrides which calls __post_init__.
        # Literal-typed field accepts only 'light' or 'dark'; runtime catches
        # invalid values via the CLI layer (Literal isn't enforced by
        # dataclasses itself), so we sanity-check via the CLI test below.
        from spectrogram_of_anything.cli import _coerce_value
        import dataclasses as _dc
        field = next(
            f for f in _dc.fields(SynthesisConfig) if f.name == "verify_theme"
        )
        _coerce_value(field, "magenta")


def test_with_overrides_revalidates_via_post_init() -> None:
    cfg = SynthesisConfig()
    with pytest.raises(ValueError, match="NOLA"):
        cfg.with_overrides(hop_length=2048)
