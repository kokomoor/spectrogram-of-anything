# spectrogram-of-anything

Convert an arbitrary PNG image into an audio waveform whose magnitude
spectrogram visually resembles the original image. The package outputs both
the synthesized `.wav` and a verification spectrogram `.png` so the result
can be inspected at a glance.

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
sxa image.png --config sample_rate=44100 --config n_iter=128
```

Or from Python:

```python
from spectrogram_of_anything import synthesize, SynthesisConfig

result = synthesize("image.png", "out.wav", "out.spec.png",
                    config=SynthesisConfig(n_iter=128))
print(result.similarity)
```

See [`architecture.md`](architecture.md) for the full specification —
algorithms, configuration, limitations, and the section-18 implementation
prompts that produced this codebase.
