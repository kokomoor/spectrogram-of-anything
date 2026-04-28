# Architecture

Notes on how `spectrogram-of-anything` is put together: the pipeline,
the configuration surface, the test layout, and the limitations you
should know about before relying on the output.

## 1. What it does

Given a PNG, produce:

1. A `.wav` audio file whose magnitude spectrogram, plotted on a log
   frequency axis, looks like the input image.
2. A `.png` of that spectrogram, rendered with the same parameters
   used during synthesis.

Defaults: 22 050 Hz, 16-bit PCM, mono, ~12 seconds per 512x512 image.

Out of scope for v1: perfectly faithful audio (impossible from
magnitude alone, see section 11), real-time / streaming synthesis,
multichannel output, animated input, GUI.

## 2. Theory

### 2.1 Forward

The spectrogram is the squared magnitude of the STFT of a real
time-domain signal `x[n]`:

```
X[m, k] = sum_{n=0..N-1} x[n + m*H] * w[n] * exp(-j*2*pi*k*n/N)
S[m, k] = |X[m, k]|^2
```

where `N = n_fft`, `H = hop_length`, `w` is the analysis window, `m`
indexes time frames, `k` indexes frequency bins.

The phase of `X` is discarded by `|.|^2`, so reconstructing `x` from
`S` is a phase-retrieval problem.

### 2.2 Inverse

Two practical approaches:

**(A) Griffin-Lim phase recovery** (the v1 default). Initialize phase
randomly, alternate forward and inverse STFT, replacing magnitude with
the target each pass. Converges to a local minimum of
`|| |STFT(x)| - M ||`. References: Griffin & Lim (1984); Perraudin,
Balazs & Sondergaard (2013) for the momentum-accelerated variant.

**(B) Additive sinusoidal synthesis**. One sine per image row at the
row's center frequency, amplitude-modulated by the row of pixel
intensities, summed. No phase recovery required. Cleaner sound but
slower for tall images. The lineage is Coagula and ARSS sine mode.

Both modes are implemented; (A) is the default. See `synthesis.py` and
`additive.py`.

### 2.3 Griffin-Lim

Two projection operators on the space of complex spectrograms:

- `P_M(X)`: replace `|X|` with the target magnitude `M`, keep phase.
- `P_C(X) = STFT(ISTFT(X))`: project onto the consistent set, i.e.
  spectrograms that are the STFT of some real signal.

Classical iteration: `X_{i+1} = P_C(P_M(X_i))`. The accelerated
("Fast") variant adds a momentum term:

```
T_i      = P_C(P_M(X_i))
X_{i+1}  = T_i + alpha * (T_i - T_{i-1})
```

`librosa.griffinlim` implements the Fast variant. We use its default
`momentum = 0.99`. Initial phase is uniform on `[-pi, pi]` with a
fixed seed for reproducibility.

### 2.4 COLA / NOLA

Overlap-add ISTFT only reconstructs cleanly if the window and hop
satisfy the Constant Overlap-Add condition:

```
sum_m w[n - m*H]^2 = constant for all n        (COLA on w^2 = NOLA)
```

A periodic Hann window of length `N` with hop `H = N/4` (75% overlap)
satisfies this. Verified empirically:
`scipy.signal.check_NOLA('hann', 2048, 1536) is True`. The check runs
inside `SynthesisConfig.__post_init__`, so a bad window/hop raises at
construction time instead of producing silently broken audio.

### 2.5 Why log frequency

Pitch perception is approximately logarithmic, and natural sound
concentrates spectral energy in the low octaves. On a linear axis the
embedded image is squashed into the bottom strip and unreadable. A log
axis gives every octave equal screen real estate and matches what
every common viewer (Audacity, Sonic Visualiser, iZotope RX) shows by
default. Aphex Twin's *Equation* is only legible on a log scale for
the same reason.

We treat the image as a log-frequency target spectrogram and resample
it onto the linear FFT grid before phase recovery.

## 3. Repository layout

```
spectrogram-of-anything/
  architecture.md              this file
  README.md                    quickstart
  pyproject.toml               metadata, deps, entry point
  Makefile                     install / test / examples / calibrate
  src/
    spectrogram_of_anything/
      __init__.py              public API
      config.py                SynthesisConfig
      image_io.py              PNG load + preprocess
      synthesis.py             image -> waveform (Griffin-Lim path)
      additive.py              image -> waveform (additive path)
      audio_io.py              WAV write
      verify.py                spectrogram render + similarity score
      cli.py                   argparse entry point
  tests/
    test_*.py                  unit + slow calibration
    fixtures/                  small generated PNGs
    conftest.py                fixture builders
  scripts/
    build_examples.py          (re)generate the bundled example PNGs
    calibrate.py               run pipeline, print similarity scores
  examples/
    sample_inputs/             checkerboard.png, face.png, text.png
    outputs/                   generated WAVs and spectrograms (gitignored)
```

Seven source modules. An earlier draft split frequency mapping,
magnitude scaling, and phase recovery into separate modules; that's
over-decomposition for a pipeline whose stages are always invoked in
one order. They're top-level functions in `synthesis.py` instead.

### Dependencies

| Package      | Version | Used for                               |
| ------------ | ------- | -------------------------------------- |
| `numpy`      | >= 1.26 | array math                             |
| `scipy`      | >= 1.11 | `signal.stft`, `signal.istft`, windows |
| `librosa`    | >= 0.10 | `griffinlim` (FGLA)                    |
| `Pillow`     | >= 10.0 | PNG decode + resize                    |
| `soundfile`  | >= 0.12 | WAV write (libsndfile binding)         |
| `matplotlib` | >= 3.8  | spectrogram rendering                  |

Dev extras: `pytest`, `pytest-cov`, optional `scikit-image` (SSIM).

## 4. Public API

```python
from spectrogram_of_anything import (
    SynthesisConfig, SynthesisResult, synthesize,
    load_image, preprocess_image,
    image_to_waveform,
    write_wav,
    render_spectrogram, similarity_score,
)
```

`SynthesisResult` carries the waveform, sample rate, output paths, and
similarity score. `synthesize()` is the convenience wrapper:

```python
result = synthesize("input.png", "out.wav", "out.spec.png",
                    config=SynthesisConfig(n_iter=128))
```

It calls `load_image`, `preprocess_image`, `image_to_waveform`,
`write_wav`, and (if a spec path is given) `render_spectrogram` +
`similarity_score`. Every step is reachable individually.

## 5. Configuration

A frozen dataclass holds every tunable. Defaults are tuned for
recognizable output on a 512x512 input.

| Field                | Default                              | Notes                           |
| -------------------- | ------------------------------------ | ------------------------------- |
| `sample_rate`        | 22050                                | Hz                              |
| `bit_depth`          | `"PCM_16"`                           | or `"FLOAT"`                    |
| `peak_dbfs`          | -1.0                                 | output normalization target     |
| `n_fft`              | 2048                                 |                                 |
| `hop_length`         | 512                                  | 75% overlap with Hann           |
| `window`             | `"hann"`                             |                                 |
| `freq_min_hz`        | 50.0                                 | bottom of image                 |
| `freq_max_hz`        | 11000.0                              | <= Nyquist                      |
| `freq_scale`         | `"log2"`                             | or `"linear"`, `"mel"`          |
| `target_rows`        | 512                                  | internal frequency grid         |
| `target_cols`        | 512                                  | internal time grid              |
| `invert_intensity`   | False                                | white = loud                    |
| `gamma`              | 1.0                                  | post-resize tone curve          |
| `resample_filter`    | `"LANCZOS"`                          | PIL resize filter               |
| `dynamic_range_db`   | 80.0                                 | black = -DR dB                  |
| `magnitude_floor`    | 1e-8                                 | numerical safety                |
| `synth_mode`         | `"griffin_lim"`                      | or `"random_phase"`, `"additive"`|
| `n_iter`             | 64                                   | Griffin-Lim iterations          |
| `momentum`           | 0.99                                 | Fast Griffin-Lim                |
| `random_seed`        | 1337                                 | determinism                     |
| `verify_dpi`         | 150                                  |                                 |
| `verify_cmap`        | `"magma"`                            | overrides theme cmap            |
| `verify_theme`       | `"dark"`                             | or `"light"`                    |
| `verify_title`       | `"spectrogram of anything"`          |                                 |
| `verify_subtitle`    | `"github.com/skokomoor/spectrogram-of-anything"` |                     |
| `verify_layout`      | `"standard"`                         | or `"linkedin_banner"`          |
| `compute_similarity` | True                                 |                                 |

`SynthesisConfig.with_overrides(**kwargs)` returns a new config with
the named fields replaced.

## 6. Image input pipeline

`load_image(path) -> np.ndarray[uint8]`

1. Open with PIL.
2. Convert palette (`"P"`) to RGBA.
3. Composite alpha (`"RGBA"`/`"LA"`) over opaque white so transparent
   pixels read as silence rather than full amplitude.
4. Convert to grayscale (`"L"`, BT.601 luminance).

`preprocess_image(img, config) -> np.ndarray[float32]`. Five steps in
this order:

1. Optional intensity invert (uint8 domain).
2. Lanczos (or configured) resize to `(target_rows, target_cols)`.
3. Normalize to `[0, 1]` float32.
4. Gamma curve.
5. Vertical flip so row 0 corresponds to the lowest frequency in the
   synthesized spectrogram.

Output: shape `(target_rows, target_cols)`, dtype float32, values in
`[0, 1]`.

## 7. Synthesis pipeline

`image_to_waveform(image, config) -> np.ndarray[float32]`. Five
stages.

### 7.1 Pixel to magnitude

dB curve: a pixel of 1 maps to 0 dB, a pixel of 0 maps to
`-dynamic_range_db`.

```
p = clip(image, 0.0, 1.0)
M = max(10 ** (DR * (p - 1) / 20), magnitude_floor)
```

The two clamps are in different domains: clip the pixel first, floor
the resulting magnitude second. With `DR=80` the formula minimum is
`10^-4`, well above the default floor `1e-8`, so the floor is inert at
defaults.

### 7.2 Resample to linear FFT bins

The image rows live on a perceptual axis (log/linear/mel); the FFT
grid is linear. We use direct interpolation in that perceptual axis:
for each linear bin `k` whose frequency falls inside
`[freq_min_hz, freq_max_hz]`, find the bracketing image rows and
linearly interpolate (the time axis is vectorized, never looped).

DC (`k=0`) and the top two Nyquist bins stay at the magnitude floor;
that's enough headroom to avoid DC offset and Nyquist ringing.

`linear` mode interpolates in Hz, `log2` in `log(Hz)`, `mel` in mel
space (HTK formula `m = 2595 * log10(1 + f/700)`).

### 7.3 Phase recovery and ISTFT

`expected_length = hop_length * (target_cols - 1)`. With
`center=True` STFT framing, this is the signal length that
round-trips to exactly `target_cols` frames.

Griffin-Lim path: delegate to `librosa.griffinlim` with `momentum=0.99`,
`init="random"`, `random_state=random_seed`, `length=expected_length`.

Random-phase path (cheap preview, useful baseline in tests):
generate uniform random phase, apply `scipy.signal.istft`, trim to
`expected_length`.

### 7.4 Peak normalization

```
target_peak = 10 ** (peak_dbfs / 20)        # -1 dBFS by default
y = y * (target_peak / max|y|)              # skipped if y is silent
```

Peak (not RMS) so we get a hard guarantee against PCM clipping.

## 8. Audio output

`write_wav(path, y, config)` is one line over `soundfile.write`,
selecting `PCM_16` or `FLOAT` based on `bit_depth`. PCM_16 by default
for universal playback; switch to FLOAT for bit-exact round-trip
testing.

## 9. Verification

`render_spectrogram(y, config, out_path) -> np.ndarray[float32]`

1. STFT with the same `n_fft`, `hop_length`, `window`, `center` as
   synthesis.
2. Magnitude to dB, normalized to peak with
   `top_db=dynamic_range_db`.
3. Plot via `librosa.display.specshow` with `y_axis="log"`, the
   configured fmin/fmax, themed colors, and the title and subtitle
   from the config.
4. Save at `verify_dpi` and return the dB-magnitude array so
   `similarity_score` can reuse it.

`similarity_score(image, spectrogram_db, config, metric="auto") ->
float`. Resamples the dB spectrogram back onto the image's
`(target_rows, target_cols)` grid using the same row-frequency helper
as synthesis, normalizes both arrays to `[0, 1]`, and returns Pearson
correlation (or SSIM if scikit-image is available).

### Calibrated thresholds (darwin/arm64, Python 3.13)

| Fixture            | Measured | Threshold (= measured - 0.05) |
| ------------------ | -------: | ----------------------------: |
| `checkerboard.png` |   0.6045 |                          0.55 |
| `face.png`         |   0.5086 |                          0.45 |
| `text.png`         |   0.8353 |                          0.78 |

Pinned in `tests/test_calibration.py` under `@pytest.mark.slow`.
Re-run `python scripts/calibrate.py` after changes to detect
regressions.

## 10. Additive synthesis (optional)

`image_to_waveform_additive(image, config) -> np.ndarray[float32]` in
`additive.py`. For each image row `r`:

1. Compute frequency `f_r = image_row_frequencies(config)[r]`.
2. Generate `sin(2*pi*f_r*n/sr + phi_r)` over `n_samples`. Per-row
   phase `phi_r` is drawn from the seeded RNG (random phase across
   rows prevents constructive-interference clipping).
3. Linearly interpolate the row's pixel values up to `n_samples`
   amplitude envelope.
4. Add the windowed sine into the running waveform.

Then peak-normalize. Wired through `synth_mode="additive"`. Cleaner
sound than Griffin-Lim, slower (`O(R * N)` for tall images).

## 11. Limitations

- **Phase loss is fundamental.** No magnitude-only inversion can
  recover the original signal. Different phase initializations produce
  different waveforms with the same spectrogram.
- **Griffin-Lim local minima.** FGLA converges to a local minimum,
  not the global one. Audible artifacts: a buzzy quality, weakness at
  low frequencies. Increase `n_iter` or switch to additive for
  cleaner sound.
- **Frequency-axis quantization.** Image rows below `freq_min_hz` and
  above `freq_max_hz` are discarded. If the input PNG has detail at
  the very top or bottom edges, widen the range or pre-crop.
- **Time resolution is bounded by hop.** A `target_cols`-wide image
  produces `target_cols * hop_length / sr` seconds of audio. At
  defaults, `512 * 512 / 22050 ~ 11.9 s`. Increasing duration without
  losing time detail means raising `target_cols`, not `hop_length`.
- **PCM_16 quantization** is around -96 dBFS. With `dynamic_range_db
  = 80` no audible content is lost. With `dynamic_range_db >= 96`
  switch to `bit_depth = "FLOAT"`.

## 12. Data flow

```
PNG ----load+preprocess---> float32 [rows, cols] in [0, 1]
                                |
                                v
                  pixel->magnitude (dB curve)
                                |
                                v
                  resample to linear FFT grid
                                |
                                v
                  Griffin-Lim or random-phase ISTFT
                                |
                                v
                          peak normalize
                                |
                  +-------------+-------------+
                  v                           v
              write WAV                 render spectrogram
                                              |
                                              v
                                        similarity score
```

Every arrow is a numpy array of explicit dtype and shape. There is no
shared mutable state, no global config, and no module imports another
module's private (underscore-prefixed) functions.

## 13. CLI

```
sxa INPUT_PNG  [--out OUT.wav] [--spec OUT.png] [--no-spec]
               [--seed N] [--banner] [--theme {light,dark}]
               [--title TITLE] [--subtitle SUBTITLE]
               [--config KEY=VAL ...] [--quiet]
```

- `INPUT_PNG`: required.
- `--out`: defaults to `INPUT.wav` next to the input.
- `--spec`: defaults to `INPUT.spec.png` next to the input;
  `--no-spec` skips it.
- `--seed`, `--banner`, `--title`, `--subtitle`, `--theme`: shorthands
  for the corresponding `--config` overrides.
- `--config KEY=VAL` (repeatable): override any field on
  `SynthesisConfig`. Type-coerced against the dataclass field type;
  unknown keys exit 1.

Exit codes: 0 success, 1 user error (bad file, invalid config), 2
synthesis failure.

## 14. Tests

| File                       | Covers                                                |
| -------------------------- | ----------------------------------------------------- |
| `test_config.py`           | defaults, frozen-ness, NOLA assertion, `with_overrides` |
| `test_image_io.py`         | RGBA composite, palette, resize, flip, gamma, invert  |
| `test_synthesis.py`        | per-stage helpers, length contract, determinism       |
| `test_audio_io.py`         | PCM_16 / FLOAT round-trip                             |
| `test_verify.py`           | spectrogram render, similarity, themes, banner aspect |
| `test_api.py`              | end-to-end `synthesize()`                             |
| `test_additive.py`         | per-row sine peak, dispatch, determinism              |
| `test_cli.py`              | flag parsing, exit codes, console script              |
| `test_calibration.py`      | slow: calibrated thresholds on bundled examples       |

`make test` runs the fast ones (~10s). `make test-all` includes the
slow calibration tests (~15s total).

## 15. Performance

On a 2024-class laptop CPU, default config (512x512, n_iter=64,
sr=22050):

- `image_io`: ~10 ms
- `synthesis`: 2-4 s (dominated by Griffin-Lim iterations)
- `audio_io`: ~5 ms
- `verify`: ~200 ms (matplotlib overhead)

Largest knobs: `n_iter` (linear in cost), `target_rows * target_cols`
(linear in cost via STFT FFTs), `n_fft` (FFT size). For batch jobs,
parallelize at the file level rather than within Griffin-Lim.

## 16. References

- Griffin, D., & Lim, J. (1984). *Signal estimation from modified
  short-time Fourier transform.* IEEE Transactions on Acoustics,
  Speech, and Signal Processing 32(2), 236-243.
- Perraudin, N., Balazs, P., & Sondergaard, P. L. (2013). *A fast
  Griffin-Lim algorithm.* IEEE WASPAA 2013.
- Smith, J. O. *Spectral Audio Signal Processing*, Stanford CCRMA
  (chapters on STFT and Constant-Overlap-Add).
- librosa documentation: `librosa.griffinlim`, `librosa.stft`,
  `librosa.feature.inverse.mel_to_audio`.
- ARSS, the *Analysis & Resynthesis Sound Spectrograph*. Open-source
  reference for sine and noise synthesis modes.
- Coagula and Photosounder. Historical reference implementations of
  additive image-to-sound synthesis.
- Aphex Twin, *Equation* (1999). Well-known prior art for
  embedded-image spectrograms; legible only on a logarithmic
  frequency axis, which is why we default to `freq_scale="log2"`.
