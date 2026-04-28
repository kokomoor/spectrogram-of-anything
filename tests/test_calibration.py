"""Calibrated similarity-score thresholds for the bundled examples.

Thresholds are the measured score on darwin/arm64 (Python 3.13) minus a
0.05 safety margin. Run ``python scripts/calibrate.py`` to recompute
them after a meaningful change to the synthesis pipeline.

These tests synthesize at full default config (512x512, n_iter=64) and
are tagged ``@pytest.mark.slow``. Run with::

    pytest -m slow
    # or
    pytest tests/test_calibration.py
"""

from __future__ import annotations

from pathlib import Path

import pytest

from spectrogram_of_anything import SynthesisConfig, synthesize

EXAMPLES = Path(__file__).resolve().parent.parent / "examples" / "sample_inputs"

CALIBRATED_THRESHOLDS = {
    "checkerboard.png": 0.55,  # measured 0.6045, threshold = measured - 0.05
    "face.png": 0.45,          # measured 0.5086
    "text.png": 0.78,          # measured 0.8353
}


@pytest.mark.slow
@pytest.mark.parametrize("filename, threshold", list(CALIBRATED_THRESHOLDS.items()))
def test_default_config_meets_calibrated_threshold(
    filename: str, threshold: float, tmp_path: Path
) -> None:
    src = EXAMPLES / filename
    if not src.exists():
        pytest.skip(f"example {filename} missing; run scripts/build_examples.py")
    cfg = SynthesisConfig()
    result = synthesize(
        src,
        tmp_path / f"{src.stem}.wav",
        tmp_path / f"{src.stem}.spec.png",
        config=cfg,
    )
    assert result.similarity is not None
    assert result.similarity >= threshold, (
        f"{filename}: similarity {result.similarity:.4f} below "
        f"calibrated threshold {threshold:.4f}; pipeline may have regressed"
    )
