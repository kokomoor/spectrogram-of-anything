"""SynthesisConfig: the single source of truth for every tunable.

Other modules pull values from a SynthesisConfig instance and are not
allowed to invent their own defaults. Construction validates the
window/hop combination against NOLA so that bad parameters fail loudly
instead of silently producing broken audio.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Any, Literal

import scipy.signal


@dataclass(frozen=True)
class SynthesisConfig:
    # audio
    sample_rate: int = 22_050
    bit_depth: Literal["PCM_16", "FLOAT"] = "PCM_16"
    peak_dbfs: float = -1.0

    # stft
    n_fft: int = 2048
    hop_length: int = 512
    window: str = "hann"

    # frequency mapping
    freq_min_hz: float = 50.0
    freq_max_hz: float = 11_000.0
    freq_scale: Literal["log2", "linear", "mel"] = "log2"

    # image preprocessing
    target_rows: int = 512
    target_cols: int = 512
    invert_intensity: bool = False
    gamma: float = 1.0
    resample_filter: str = "LANCZOS"

    # magnitude scaling
    dynamic_range_db: float = 80.0
    magnitude_floor: float = 1e-8

    # phase recovery
    synth_mode: Literal["griffin_lim", "random_phase", "additive"] = "griffin_lim"
    n_iter: int = 64
    momentum: float = 0.99
    random_seed: int = 1337

    # verification
    verify_dpi: int = 150
    verify_cmap: str = "magma"
    compute_similarity: bool = True
    verify_theme: Literal["light", "dark"] = "dark"
    verify_title: str = "spectrogram of anything"
    verify_subtitle: str = "github.com/skokomoor/spectrogram-of-anything"
    verify_layout: Literal["standard", "linkedin_banner"] = "standard"

    def __post_init__(self) -> None:
        # NOLA is what makes overlap-add ISTFT actually reconstruct. A
        # bad window/hop combination silently produces broken audio, so
        # fail fast at construction time.
        if not scipy.signal.check_NOLA(
            self.window, self.n_fft, self.n_fft - self.hop_length
        ):
            raise ValueError(
                f"window={self.window!r} with n_fft={self.n_fft} and "
                f"hop_length={self.hop_length} fails NOLA, so ISTFT cannot "
                f"reconstruct. Pick a window and hop that satisfy "
                f"scipy.signal.check_NOLA (e.g. hann at hop=n_fft//4)."
            )
        if self.freq_max_hz > self.sample_rate / 2:
            raise ValueError(
                f"freq_max_hz={self.freq_max_hz} exceeds Nyquist "
                f"({self.sample_rate / 2}). Lower freq_max_hz or raise "
                f"sample_rate."
            )
        if self.freq_min_hz <= 0:
            raise ValueError(
                f"freq_min_hz must be > 0 for log and mel scales; got "
                f"{self.freq_min_hz}."
            )
        if self.freq_min_hz >= self.freq_max_hz:
            raise ValueError(
                f"freq_min_hz ({self.freq_min_hz}) must be < freq_max_hz "
                f"({self.freq_max_hz})."
            )

    def with_overrides(self, **kwargs: Any) -> "SynthesisConfig":
        """Return a new config with the given fields replaced."""
        return dataclasses.replace(self, **kwargs)
