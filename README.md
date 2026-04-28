# spectrogram-of-anything

Take a PNG, get back an audio file whose spectrogram looks like the
picture. Useful for hidden-image audio (Aphex Twin's *Equation*, Venetian
Snares' *Look*, etc.), banner art, or just messing around.

The package writes two files: the synthesized `.wav` and a `.png`
spectrogram so you can verify the result without leaving the shell.

## Install

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Use

```bash
sxa path/to/image.png                          # writes image.wav + image.spec.png
sxa image.png --out out.wav --spec out.png     # explicit paths
sxa image.png --no-spec                        # skip verification render
sxa image.png --banner                         # 1584x396 LinkedIn-banner aspect
sxa image.png --title "Custom" --subtitle "github.com/you/repo"
sxa image.png --config sample_rate=44100 --config n_iter=128
```

Or from Python:

```python
from spectrogram_of_anything import synthesize, SynthesisConfig

result = synthesize(
    "image.png", "out.wav", "out.spec.png",
    config=SynthesisConfig(n_iter=128),
)
print(result.similarity)
```

## How it works

1. Load and preprocess the PNG into a `(rows, cols)` grayscale array.
2. Map pixel intensity to magnitude on a dB curve.
3. Resample the perceptual frequency axis (log, linear, or mel) onto
   the linear FFT grid.
4. Recover phase iteratively with Griffin-Lim and inverse-STFT to a
   waveform.
5. Peak-normalize and write the WAV.
6. Render the verification spectrogram by computing the STFT of the
   waveform we just wrote.

See [`architecture.md`](architecture.md) for the full design notes:
algorithms, configuration fields, calibrated similarity thresholds,
limitations.

## Tests

```bash
make test           # fast unit tests
make test-all       # includes the slow calibration tests
make examples       # render the bundled examples into examples/outputs/
```
