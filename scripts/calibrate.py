"""Run the default-config pipeline on every bundled example and print the
similarity score for each. Used to pin the calibrated thresholds in
``tests/test_calibration.py``.

    python scripts/calibrate.py
"""

from __future__ import annotations

from pathlib import Path

from spectrogram_of_anything import SynthesisConfig, synthesize

ROOT = Path(__file__).resolve().parent.parent
INPUTS = ROOT / "examples" / "sample_inputs"
OUTPUTS = ROOT / "examples" / "outputs"


def main() -> None:
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    cfg = SynthesisConfig()
    print(f"# similarity scores @ default config (target_rows={cfg.target_rows}, "
          f"n_iter={cfg.n_iter}, freq_scale={cfg.freq_scale})")
    for png in sorted(INPUTS.glob("*.png")):
        wav = OUTPUTS / f"{png.stem}.wav"
        spec = OUTPUTS / f"{png.stem}.spec.png"
        result = synthesize(png, wav, spec, config=cfg)
        print(f"{png.name:25s}  similarity = {result.similarity:+.4f}")


if __name__ == "__main__":
    main()
