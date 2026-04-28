# Spectrogram-of-Anything — Architecture

> A small, robust Python library + CLI that converts an arbitrary PNG image into
> an audio waveform whose magnitude spectrogram visually resembles the original
> image, then renders a verification spectrogram so the result can be inspected
> at a glance.

This document is the **authoritative implementation specification**. A
competent engineer with this document, an IDE, and the listed dependencies
should be able to produce a working v1 without further design input. Every
load-bearing parameter, equation, and module boundary is stated explicitly.
Anything not stated is intentionally out of scope.

---

## 1. Problem statement

**Input.** A PNG file on disk. Any aspect ratio, any size, any bit depth that
Pillow can decode. RGB, RGBA, grayscale, and palettized images are all valid.

**Outputs.**

1. A `.wav` audio file (default 22 050 Hz, 16-bit PCM, mono) whose magnitude
   short-time Fourier transform (STFT), when rendered as a log-frequency
   heatmap, visually resembles the input image.
2. A `.png` verification spectrogram rendered from that audio file. Looking at
   this spectrogram alone, a human should be able to identify the source image.

**Non-goals (v1).**

- Perfectly faithful audio (phase information is mathematically lost in any
  magnitude-only spectrogram inversion — see §11).
- Real-time / streaming synthesis.
- Stereo or multichannel output (mono only).
- Animated or video input.
- A GUI. (CLI only.)

---

## 2. Theoretical background

### 2.1 The forward problem

A spectrogram is the squared magnitude of the short-time Fourier transform of
a real-valued time-domain signal `x[n]`:

```
X[m, k] = Σ_{n=0..N-1} x[n + m·H] · w[n] · exp(-j·2π·k·n / N)
S[m, k] = |X[m, k]|²
```

where:
- `N` = FFT length (`n_fft`)
- `H` = hop length in samples
- `w[n]` = analysis window (Hann)
- `m` = frame index (column of the spectrogram)
- `k` = frequency bin index (row of the spectrogram)

The phase of `X[m, k]` is **discarded** when forming `S`. Recovering `x[n]`
from `S` is therefore a phase-retrieval problem.

### 2.2 The inverse problem

Given a target magnitude spectrogram `M[m, k] = √S[m, k]`, find a real signal
`x[n]` whose STFT magnitude is as close as possible to `M`. Two practical
families of solutions exist:

**(A) Iterative phase recovery via Griffin–Lim** *(primary v1 path).* Start
with a random phase estimate, repeatedly inverse-STFT and forward-STFT, each
time replacing the magnitude with the target `M`. Converges to a local
minimum of `‖|STFT(x)| − M‖`. References: Griffin & Lim 1984; Perraudin,
Balazs & Søndergaard 2013 (*Fast Griffin–Lim* with momentum).

**(B) Additive sinusoidal synthesis** *(optional extension, §10).* For each
image row, generate a sine wave at the row’s center frequency whose amplitude
envelope is the row of pixel intensities. Sum across rows. No phase recovery
is needed because phases are chosen by construction. Cleaner sound, much
slower for large grids, used by Coagula and ARSS sine mode.

V1 implements (A). The codebase is structured so (B) can be dropped in as an
alternative `--synth additive` mode without disturbing the rest of the
pipeline.

### 2.3 Griffin–Lim, formally

Define two projection operators on the space of complex spectrograms:

- `P_M(X)`: replace the magnitude of `X` with the target `M`, keep the phase:
  `P_M(X) = M ⊙ exp(j · arg(X))`.
- `P_C(X) = STFT(ISTFT(X))`: project onto the set of *consistent* spectrograms
  — i.e., those that are the STFT of some time-domain signal. ISTFT here is
  the standard weighted overlap-add inverse.

The classical Griffin–Lim iteration is:

```
X_{i+1} = P_C(P_M(X_i))                                     (GLA)
```

The accelerated *Fast Griffin–Lim* iteration with momentum `α ∈ [0, 1)` is:

```
T_i     = P_C(P_M(X_i))
X_{i+1} = T_i + α · (T_i − T_{i-1})                         (FGLA)
```

`librosa.griffinlim` implements FGLA with `momentum` defaulting to 0.99; we
use the same. Initial phase is uniform random in `[-π, π]` with a fixed seed
for reproducibility.

### 2.4 Constant-overlap-add (COLA / NOLA)

Perfect reconstruction by weighted overlap-add ISTFT requires that the chosen
window `w[n]` and hop `H` satisfy the Constant-Overlap-Add condition:

```
Σ_m w[n − m·H]² = constant for all n         (COLA on w², equivalently NOLA)
```

A periodic Hann window of length `N` with hop `H = N/4` (75 % overlap)
satisfies COLA. We use exactly this combination throughout. Empirically
verified: `scipy.signal.check_NOLA('hann', 2048, 2048-512) is True` and
`scipy.signal.check_COLA('hann', 2048, 2048-512) is True` on SciPy 1.11+.
**Do not change the window or overlap without re-verifying** — call
`check_NOLA` at startup (see §16).

### 2.5 Why log-frequency

The human ear perceives pitch approximately logarithmically, and most natural
sound has more spectral energy in the low octaves. Image content drawn on a
linear-frequency spectrogram is squashed into the bottom strip and is hard to
see. A logarithmic frequency axis gives every octave equal screen real
estate, which both (a) makes the embedded image legible to a human inspector
and (b) matches the way every common spectrogram viewer (Audacity,
Sonic Visualiser, iZotope RX) plots audio. Aphex Twin’s *Equation* and
similar embedded-image tracks are only legible on a log scale for the same
reason.

We therefore treat the image as a **log-frequency** target spectrogram and
resample it onto the linear FFT grid before phase recovery (§7.3).

---

## 3. Repository layout

```
spectrogram-of-anything/
├── architecture.md              ← this file
├── README.md                    ← user-facing quickstart
├── pyproject.toml               ← project metadata, deps, entry point
├── src/
│   └── spectrogram_of_anything/
│       ├── __init__.py          ← public API re-exports
│       ├── config.py            ← SynthesisConfig dataclass + defaults
│       ├── image_io.py          ← PNG load + preprocess pipeline
│       ├── synthesis.py         ← image → waveform (freq map, mag, GL, ISTFT)
│       ├── additive.py          ← optional additive sine synth (extension)
│       ├── audio_io.py          ← WAV write + peak normalize
│       ├── verify.py            ← waveform → verification spectrogram PNG
│       └── cli.py               ← argparse entry point
├── tests/
│   ├── test_image_io.py
│   ├── test_synthesis.py
│   ├── test_audio_io.py
│   ├── test_verify.py
│   └── fixtures/                ← small sample PNGs
├── scripts/                     ← repo-only utilities (not packaged)
│   ├── build_examples.py        ← regenerate example PNGs
│   └── calibrate.py             ← run pipeline + print similarity scores
├── Makefile                     ← install / test / examples / calibrate
└── examples/
    ├── sample_inputs/            ← checkerboard.png, face.png, text.png
    └── outputs/                  ← generated .wav + .spec.png (gitignored)
```

### 3.1 Why this granularity

Seven modules, each with a single responsibility expressed in its name. An
earlier draft split frequency mapping, magnitude scaling, and phase recovery
into separate modules — that is over-decomposition for a pipeline whose
stages are always invoked together in one order. They live as clearly named
top-level functions inside `synthesis.py` instead.

### 3.2 Dependencies

Pin in `pyproject.toml`. Versions here are a known-good baseline.

| Package      | Version   | Used for                                |
| ------------ | --------- | --------------------------------------- |
| `numpy`      | ≥ 1.26    | array math                              |
| `scipy`      | ≥ 1.11    | `signal.stft`, `signal.istft`, windows  |
| `librosa`    | ≥ 0.10    | `griffinlim` (FGLA implementation)      |
| `Pillow`     | ≥ 10.0    | PNG decode + resize                     |
| `soundfile`  | ≥ 0.12    | WAV write (libsndfile binding)          |
| `matplotlib` | ≥ 3.8     | verification spectrogram rendering      |

Test-only: `pytest`, `pytest-cov`, optional `scikit-image` (SSIM in §9).

---

## 4. Public API

`src/spectrogram_of_anything/__init__.py` defines `SynthesisResult` and the
end-to-end convenience entry point `synthesize`, then re-exports the rest of
the public surface:

```python
from dataclasses import dataclass
from pathlib import Path
import numpy as np

from .config    import SynthesisConfig
from .image_io  import load_image, preprocess_image
from .synthesis import image_to_waveform
from .audio_io  import write_wav
from .verify    import render_spectrogram, similarity_score

@dataclass(frozen=True)
class SynthesisResult:
    waveform:        np.ndarray       # mono float32 in [-1, 1]
    sample_rate:     int
    wav_path:        Path
    spec_path:       Path | None      # None when --no-spec
    similarity:      float | None     # None when compute_similarity=False

def synthesize(
    image_path: str | Path,
    wav_path:   str | Path,
    spec_path:  str | Path | None = None,
    config:     SynthesisConfig | None = None,
) -> SynthesisResult:
    """End-to-end: PNG in, WAV (+ optional verification PNG) out."""
    cfg = config or SynthesisConfig()
    raw = load_image(image_path)
    img = preprocess_image(raw, cfg)
    y   = image_to_waveform(img, cfg)
    write_wav(wav_path, y, cfg)
    sim = None
    if spec_path is not None:
        spec_arr = render_spectrogram(y, cfg, spec_path)
        if cfg.compute_similarity:
            sim = similarity_score(img, spec_arr, cfg)
    return SynthesisResult(
        waveform=y, sample_rate=cfg.sample_rate,
        wav_path=Path(wav_path),
        spec_path=Path(spec_path) if spec_path is not None else None,
        similarity=sim,
    )

__all__ = [
    "SynthesisConfig", "SynthesisResult", "synthesize",
    "load_image", "preprocess_image",
    "image_to_waveform",
    "write_wav",
    "render_spectrogram", "similarity_score",
]
```

`render_spectrogram` therefore returns the dB-scaled STFT magnitude array it
plotted (so the caller can score similarity without recomputing the STFT) in
addition to writing the file. Update §9.1 accordingly.

---

## 5. Configuration (`config.py`)

A single immutable dataclass holds every tunable. Defaults are chosen for
"image visible at a glance" output quality on a 512×512 input.

```python
from dataclasses import dataclass, field
from typing import Literal

@dataclass(frozen=True)
class SynthesisConfig:
    # ── Audio ───────────────────────────────────────────────────────────
    sample_rate:        int   = 22_050           # Hz
    bit_depth:          Literal["PCM_16", "FLOAT"] = "PCM_16"
    peak_dbfs:          float = -1.0             # output normalization target

    # ── STFT ────────────────────────────────────────────────────────────
    n_fft:              int   = 2048             # FFT size (= window length)
    hop_length:         int   = 512              # 75% overlap, COLA w/ Hann
    window:             str   = "hann"

    # ── Frequency mapping ───────────────────────────────────────────────
    freq_min_hz:        float = 50.0             # bottom of image
    freq_max_hz:        float = 11_000.0         # top of image (≤ Nyquist)
    freq_scale:         Literal["log2", "linear", "mel"] = "log2"

    # ── Image preprocessing ─────────────────────────────────────────────
    target_rows:        int   = 512              # internal frequency grid
    target_cols:        int   = 512              # internal time grid
    invert_intensity:   bool  = False            # white = loud (default)
    gamma:              float = 1.0              # post-resize tone curve
    resample_filter:    str   = "LANCZOS"

    # ── Magnitude scaling ───────────────────────────────────────────────
    dynamic_range_db:   float = 80.0             # black pixel = -80 dB
    magnitude_floor:    float = 1e-8             # numerical safety floor

    # ── Phase recovery ──────────────────────────────────────────────────
    synth_mode:         Literal["griffin_lim", "random_phase", "additive"] = "griffin_lim"
    n_iter:             int   = 64               # FGLA iterations
    momentum:           float = 0.99             # FGLA momentum (Perraudin 2013)
    random_seed:        int   = 1337             # deterministic phase init

    # ── Verification ────────────────────────────────────────────────────
    verify_dpi:         int   = 150
    verify_cmap:        str   = "magma"
    compute_similarity: bool  = True
```

All defaults are stated here once. No other file may invent its own default
for any of these values; pull from the config object.

---

## 6. Image input pipeline (`image_io.py`)

Two pure functions. No I/O side effects beyond `load_image`’s read.

### 6.1 `load_image(path) -> np.ndarray`

1. Open with `PIL.Image.open(path)`.
2. If mode is `"P"` (palettized), `convert("RGBA")`.
3. If image has alpha (`"RGBA"` or `"LA"`), composite over an opaque white
   background so transparent regions become quiet rather than loud:
   `Image.alpha_composite(white_bg, img)`.
4. Convert to luminance using BT.709 weights: `convert("L")`. Pillow’s `"L"`
   already applies `0.299 R + 0.587 G + 0.114 B` (BT.601); for v1 that is
   acceptable and identical for grayscale inputs. If a follow-up wants strict
   BT.709 weights, replace with `np.dot(rgb, [0.2126, 0.7152, 0.0722])`.
5. Return as `np.ndarray[uint8]` of shape `(H, W)`.

### 6.2 `preprocess_image(img, config) -> np.ndarray[float32]`

Ordered steps. Order is load-bearing — do not reorder.

1. **Optional invert** — if `config.invert_intensity`, `img = 255 - img`.
2. **Resize** to `(config.target_rows, config.target_cols)` with the named
   `resample_filter` (`Image.Resampling.LANCZOS` by default). Anti-aliased
   downsampling matters for visual fidelity at small grid sizes.
3. **Normalize to `[0, 1]`** as `float32`: `img / 255.0`.
4. **Gamma** — `img ** config.gamma`. Default `1.0` is a no-op. Values < 1
   brighten midtones (more sound energy in subtle features); values > 1
   darken (more contrast).
5. **Vertical flip** — `np.flipud(img)`. PIL's coordinate origin is top-left
   (row 0 = top of picture); a spectrogram's convention is frequency-up
   (row 0 = lowest frequency). After this flip the first row of the array
   corresponds to the lowest frequency and the last row to the highest,
   so a "what you see at the top of the PNG ends up at the top of the
   spectrogram" guarantee holds end-to-end. §7.2 honors this convention
   directly — `M_img[0, :]` is treated as `freq_min_hz` content.

Output: `np.ndarray[float32]`, shape `(target_rows, target_cols)`,
values in `[0, 1]`, with row 0 = lowest frequency.

---

## 7. Synthesis pipeline (`synthesis.py`)

Public entry point:

```python
def image_to_waveform(
    image: np.ndarray,            # (rows, cols) float32 in [0,1], row 0 = low freq
    config: SynthesisConfig,
) -> np.ndarray:                  # mono float32 waveform in [-1, 1]
```

Internally five stages (numbered §7.1 – §7.5), each a private helper. They
are pure functions that take arrays + config and return arrays. Test each
stage in isolation.

### 7.1 Stage 1 — Pixel → linear magnitude

dB-mapped intensity → linear magnitude. The mapping treats a pixel value of
1 as 0 dB and a pixel value of 0 as `-dynamic_range_db`:

```
p_clipped   = clip(p, 0.0, 1.0)                    # pixel domain
M_raw       = 10 ** ( dynamic_range_db * (p_clipped - 1) / 20 )
M_img[r, c] = max(M_raw, magnitude_floor)          # numerical safety
```

The two clamps live in different domains and must be applied in this order:
clip the **pixel** to `[0, 1]` first, then floor the resulting **magnitude**
at `magnitude_floor`. With `dynamic_range_db = 80` the formula minimum is
`10^-4`, well above the default `magnitude_floor = 1e-8` — so the floor is
inert at defaults and only matters if a downstream user lowers
`dynamic_range_db` or extends the range below 0 dB.

This matches how human eyes interpret displayed spectrograms (which are
log-scale) and avoids the "everything sounds equally loud, nothing visible"
result of a linear pixel-to-magnitude map.

Result: `M_img` of shape `(target_rows, target_cols)`, dtype `float32`,
values in `[max(magnitude_floor, 10^(-DR/20)), 1]`.

### 7.2 Stage 2 — Build the linear-frequency target spectrogram

This is the load-bearing step. Image rows are *log-spaced* by definition of
`freq_scale="log2"`; the STFT grid is *linearly* spaced. We must resample
between them.

We choose **direct interpolation** (advisor-recommended) over the heavier
mel-filterbank-pseudoinverse approach because it is deterministic, does not
require NNLS, and is sufficient for image-fidelity work where each image row
already represents a smooth band.

Algorithm:

1. Define the linear FFT bin frequencies:
   `f_lin[k] = k * sample_rate / n_fft` for `k = 0 .. n_fft//2`.
2. Define the image-row frequencies on the configured scale. For `log2`:
   `f_img[r] = freq_min_hz * (freq_max_hz / freq_min_hz) ** (r / (target_rows - 1))`.
   For `linear`: `np.linspace(freq_min_hz, freq_max_hz, target_rows)`. For
   `mel`: convert via the standard HTK formula
   `m = 2595 · log10(1 + f/700)`, lay rows uniformly in mel-space, convert
   back.
3. Allocate `M_lin` of shape `(n_fft//2 + 1, target_cols)` filled with
   `magnitude_floor`.
4. **DC and Nyquist headroom.** Reserve bins `[0]` (DC) and the top 2 bins
   (Nyquist ringing) — leave them at the floor. Active bin range is
   `k_lo = 1` through `k_hi = n_fft//2 - 2`.
5. For each active linear bin `k` in `[k_lo, k_hi]`:
   - If `f_lin[k] < freq_min_hz` or `f_lin[k] > freq_max_hz`, leave at floor.
   - Otherwise locate `f_lin[k]` between adjacent image rows on the log
     axis: find `r` such that `f_img[r] ≤ f_lin[k] < f_img[r+1]`, compute
     the fractional position `t = (log2(f_lin[k]) - log2(f_img[r])) /
     (log2(f_img[r+1]) - log2(f_img[r]))`, and linearly interpolate every
     time column:
     `M_lin[k, :] = (1 - t) · M_img[r, :] + t · M_img[r+1, :]`.

   Vectorize across `c` (time axis) — never loop over time frames.

The result `M_lin` is a magnitude STFT matrix (linear frequency, linear time)
ready for phase recovery.

### 7.3 Stage 3 — Phase recovery + ISTFT (one stage; mode-dispatched)

Branch on `config.synth_mode`. Both branches produce a real-valued
time-domain waveform `y` of length `expected_length` samples, where:

```
expected_length = config.hop_length * (config.target_cols - 1)
```

This formula is empirically verified: with `center=True`, a signal of length
`(T-1) · hop` produces exactly `T` STFT frames on round-trip with the same
`n_fft / hop_length / window`. Passing `length` prevents trailing-silence
drift from accumulating across iterations.

**Branch A — `synth_mode = "griffin_lim"` (default).** Delegate to
`librosa.griffinlim`, which takes a *magnitude* spectrogram and handles its
own seeded random phase init internally:

```python
y = librosa.griffinlim(
    S            = M_lin,                 # magnitude only
    n_iter       = config.n_iter,
    hop_length   = config.hop_length,
    win_length   = config.n_fft,
    n_fft        = config.n_fft,
    window       = config.window,
    center       = True,
    momentum     = config.momentum,
    init         = "random",
    random_state = config.random_seed,    # determinism contract
    length       = expected_length,
)
```

**Branch B — `synth_mode = "random_phase"`.** Single ISTFT, no iteration.
Useful for fast previews and as a noisy baseline in tests:

```python
rng    = np.random.default_rng(config.random_seed)
phase  = rng.uniform(-np.pi, np.pi, size=M_lin.shape).astype(np.float32)
S_init = M_lin * np.exp(1j * phase)
_, y   = scipy.signal.istft(
    S_init,
    fs       = config.sample_rate,
    window   = config.window,
    nperseg  = config.n_fft,
    noverlap = config.n_fft - config.hop_length,
    nfft     = config.n_fft,
    input_onesided = True,
    boundary = True,
)
y = y[:expected_length]
```

The seeded RNG is only consulted in Branch B; in Branch A determinism is
delegated entirely to `librosa.griffinlim`'s `random_state`. Both branches
satisfy the same input/output contract.

### 7.4 Stage 4 — Output normalization

```
target_peak = 10 ** (peak_dbfs / 20)        # default: 10^-0.05 ≈ 0.891
peak        = np.max(np.abs(y))
if peak > 0:
    y = y * (target_peak / peak)
```

Peak-normalize to `peak_dbfs` (default −1 dBFS) to leave headroom and
guarantee no clipping on WAV write. Do **not** RMS-normalize: peak control
is what prevents clipping on PCM output.

### 7.5 Stage 5 — Return

Return `y` as `np.ndarray[float32]`, shape `(n_samples,)`, in `[-1, 1]`.
The caller decides whether to write to disk.

---

## 8. Audio output (`audio_io.py`)

Single function:

```python
def write_wav(path: str | Path, y: np.ndarray, config: SynthesisConfig) -> None:
    subtype = {"PCM_16": "PCM_16", "FLOAT": "FLOAT"}[config.bit_depth]
    soundfile.write(path, y, config.sample_rate, subtype=subtype)
```

Default subtype `PCM_16` for universal playback compatibility. Switch to
`FLOAT` (32-bit) when bit-exact round-trip testing is needed (PCM_16
quantization changes the verification spectrogram by ~−96 dB).

---

## 9. Verification (`verify.py`)

Two functions.

### 9.1 `render_spectrogram(y, config, out_path) -> np.ndarray`

1. Compute STFT with the *same* `n_fft`, `hop_length`, `window` used in
   synthesis. Use `librosa.stft` for consistency:
   `D = librosa.stft(y, n_fft=…, hop_length=…, window=…, center=True)`.
2. Magnitude → dB:
   `S_db = librosa.amplitude_to_db(np.abs(D), ref=np.max, top_db=dynamic_range_db)`.
3. Plot with `matplotlib.pyplot` + `librosa.display.specshow` using
   `y_axis="log"`, `sr=config.sample_rate`, `hop_length=config.hop_length`,
   `cmap=config.verify_cmap`, `fmin=config.freq_min_hz`,
   `fmax=config.freq_max_hz`.
4. Save to `out_path` at `config.verify_dpi`.
5. Return `S_db` (the un-plotted dB-magnitude array, shape
   `(n_fft//2+1, n_frames)`) so the caller can pass it to
   `similarity_score` without recomputing the STFT.

The y-axis uses the same `log` scale and `freq_min_hz / freq_max_hz` bounds
used during synthesis. Without this, the verification image looks unrelated
to the input even when the audio is correct.

### 9.2 `similarity_score(image, spectrogram_db, config) -> float`

Numerical sanity check that the implementer can assert against in tests.

1. Resample `spectrogram_db` to `(target_rows, target_cols)` on a
   log-frequency axis matching §7.2 step 2. Reuse the same bin-mapping
   helper used in synthesis (DRY) but applied in the *forward* direction
   (linear bins → log bins).
2. Normalize both `image` and the resampled spectrogram to `[0, 1]`.
3. Compute and return *either*:
   - 2-D Pearson correlation coefficient (no extra dependency), or
   - SSIM via `skimage.metrics.structural_similarity` (optional dep).

The CLI prints this score on completion. **Calibrated v1 thresholds**
(measured 2026-04-28 on `darwin arm64`, Python 3.13, default config —
512×512, `n_iter=64`, `freq_scale=log2`):

| Fixture            | Measured | Threshold (= measured − 0.05) |
| ------------------ | -------: | ----------------------------: |
| `checkerboard.png` |   0.6045 |                          0.55 |
| `face.png`         |   0.5086 |                          0.45 |
| `text.png`         |   0.8353 |                          0.78 |

These thresholds are pinned in `tests/test_calibration.py` under
`@pytest.mark.slow`. Re-run `python scripts/calibrate.py` after any
synthesis-pipeline change to detect regressions and re-pin.

---

## 10. Optional extension — additive sinusoidal synthesis (`additive.py`)

Documented for completeness; **not built in v1**. The interface mirrors
`image_to_waveform`:

```python
def image_to_waveform_additive(
    image: np.ndarray, config: SynthesisConfig,
) -> np.ndarray:
```

Algorithm sketch (Coagula / ARSS-sine lineage):

1. Compute per-row frequencies `f_img[r]` exactly as §7.2 step 2.
2. Allocate output `y` of length `n_samples = hop_length * (target_cols - 1)`.
3. For each row `r`:
   - Generate amplitude envelope `a[n]` by linearly interpolating
     `image[r, :]` from `target_cols` samples up to `n_samples`.
   - Generate sine: `s[n] = sin(2π · f_img[r] · n / sr + φ_r)`, where
     `φ_r ∼ U(0, 2π)` per row from the seeded RNG (random per-oscillator
     phase prevents constructive-interference clipping).
   - Add `a[n] · s[n]` into `y`.
4. Peak-normalize as in §7.4.

Trade-offs: cleaner sound, much slower for tall images (`target_rows`
oscillators × `n_samples` per row = O(R·N) work), no implicit windowing.

Wired through CLI as `--config synth_mode=additive` (no dedicated short
flag in v1; the generic `--config KEY=VAL` mechanism handles it). Adding
this mode must not require changes to `image_io.py`, `audio_io.py`, or
`verify.py`.

---

## 11. Limitations (state plainly in README too)

- **Phase loss is fundamental.** No magnitude-only inversion can recover the
  original signal; it only finds *some* signal whose magnitude matches.
  Different phase initializations produce different audio with the same
  spectrogram.
- **Griffin–Lim local minima.** FGLA converges to a local minimum, not the
  global one. Audible artifacts include a buzzy, robotic quality and
  particular weakness at low frequencies (Aalto Speech Processing handbook
  flags this explicitly). Increase `n_iter` or switch to additive for
  cleaner sound.
- **Frequency-axis quantization.** Image rows below `freq_min_hz` and above
  `freq_max_hz` are discarded. If the input PNG has detail near the very
  top or bottom edges, widen the range or pre-crop.
- **Time resolution is bounded by hop length.** A `target_cols`-wide image
  produces an audio clip of `target_cols · hop_length / sr` seconds. At
  defaults: `512 · 512 / 22 050 ≈ 11.9 s`. Increasing duration without
  losing time detail requires increasing `target_cols` (more time frames),
  not increasing `hop_length`.
- **Quantization noise** of `PCM_16` is ~−96 dBFS. With
  `dynamic_range_db = 80`, no audible image content is lost. With
  `dynamic_range_db ≥ 96`, switch to `bit_depth = "FLOAT"`.

---

## 12. Data-flow diagram

```
                 ┌─────────────────┐
   PNG file ───▶ │   image_io      │   (load + preprocess)
                 │ load_image      │
                 │ preprocess_image│
                 └────────┬────────┘
                          │  np.float32 [rows, cols] ∈ [0,1]
                          ▼
                 ┌─────────────────┐
                 │   synthesis     │
                 │  image_to_      │
                 │   waveform      │
                 │ ┌─────────────┐ │
                 │ │ pixel→mag   │ │   dB-curve mapping (§7.1)
                 │ │ row→bin     │ │   log→linear interpolation (§7.2)
                 │ │ phase+ISTFT │ │   griffin_lim | random_phase (§7.3)
                 │ │ normalize   │ │   peak to −1 dBFS (§7.4)
                 │ └─────────────┘ │
                 └────────┬────────┘
                          │  np.float32 [n_samples] ∈ [-1,1]
                          ├──────────────────────┐
                          ▼                      ▼
                 ┌─────────────────┐    ┌─────────────────┐
                 │   audio_io      │    │     verify      │
                 │   write_wav     │    │ render_spec...  │
                 │                 │    │ similarity_...  │
                 └────────┬────────┘    └────────┬────────┘
                          │                      │
                          ▼                      ▼
                       .wav file              .png + score
```

Every arrow is a `numpy.ndarray` of explicit dtype and shape stated above.
There is no shared mutable state, no global config object, and no module
imports another module’s private functions. `synthesis.py` does not import
`audio_io.py` and vice versa — they communicate only through arrays held by
the caller.

---

## 13. CLI specification (`cli.py`)

`argparse`-based, single command:

```
sxa  INPUT_PNG  [--out OUT.wav] [--spec OUT.png] [--config KEY=VAL ...]
```

Behavior:

- `INPUT_PNG`: required. Path to a `.png`.
- `--out`: defaults to `INPUT.wav` next to the input.
- `--spec`: defaults to `INPUT.spec.png` next to the input. Pass `--no-spec`
  to skip verification rendering.
- `--config KEY=VAL` (repeatable): override any field on `SynthesisConfig`.
  Type-coerce against the dataclass field type. Example:
  `--config sample_rate=44100 --config n_iter=128`.
- `--seed N`: shorthand for `--config random_seed=N`.
- `--quiet`: suppress progress and similarity output.

Exit codes: `0` success, `1` user error (bad file, invalid config), `2`
runtime failure (numerical NaN, write error). Print the similarity score and
output paths on success unless `--quiet`.

The entry point is registered in `pyproject.toml`:

```
[project.scripts]
sxa = "spectrogram_of_anything.cli:main"
```

---

## 14. Testing strategy (`tests/`)

Unit tests, fast enough to run on every commit (< 5 s total).

| File                      | Covers                                                                 |
| ------------------------- | ---------------------------------------------------------------------- |
| `test_image_io.py`        | RGBA → grayscale composite; resize correctness; flipud orientation.    |
| `test_synthesis.py`       | Pixel→magnitude curve (3 known points); log/linear bin mapping (a      |
|                           | row at the lowest image row maps to a bin near `freq_min_hz`);         |
|                           | full pipeline determinism with fixed seed; similarity ≥ thresholds     |
|                           | from §9.2 on bundled fixtures.                                         |
| `test_audio_io.py`        | WAV round-trip preserves samples to within PCM_16 quantization.        |
| `test_verify.py`          | `similarity_score` returns 1.0 ± ε when fed image and STFT of the      |
|                           | exact same image-as-magnitude with random phase (sanity ceiling).      |
| `test_cli.py`             | `--config KEY=VAL` parsing and type coercion.                          |

Fixtures live in `tests/fixtures/` and are kept tiny (≤ 64×64) so the test
suite stays fast. The full-quality similarity assertions use the
`examples/sample_inputs/` PNGs at default `512×512` and are tagged
`@pytest.mark.slow` for opt-in.

---

## 15. Performance envelope (informational)

On a 2024-class laptop CPU, default config (`512×512`, `n_iter=64`,
`sr=22 050`):

- `image_io`: ~10 ms
- `synthesis`: ~2–4 s (dominated by Griffin–Lim iterations)
- `audio_io`: ~5 ms
- `verify`: ~200 ms (matplotlib overhead)

Not optimized. Largest knobs: `n_iter` (linear in cost), `target_rows ×
target_cols` (linear in cost via STFT FFTs), `n_fft` (FFT size). For batch
processing, parallelize at the *file* level — don’t parallelize within
Griffin–Lim.

---

## 16. Acceptance checklist (v1)

A v1 implementation is complete when **every box** is true:

- [x] `pip install -e .` succeeds with the dependencies in §3.2.
- [x] `sxa examples/sample_inputs/checkerboard.png` produces a `.wav` and a
      `.spec.png` in the same directory.
- [x] The `.spec.png` visibly shows the checkerboard pattern; a human shown
      only the spectrogram can identify the source. (Verified visually for
      `checkerboard.png`, `face.png`, and `text.png` — all three are
      immediately recognizable.)
- [x] Calibrated thresholds (§9.2) met: `checkerboard ≥ 0.55`,
      `face ≥ 0.45`, `text ≥ 0.78` — measured 0.6045 / 0.5086 / 0.8353.
- [x] Re-running with the same input + default seed on the **same machine
      and same NumPy/SciPy/librosa build** produces a `.wav` whose samples
      are PCM_16-quantized-equal to the previous run (`np.array_equal` on
      the int16 sample arrays). Cross-platform / cross-BLAS bit-identity
      is *not* required — FFT and BLAS dispatch differ enough that
      enforcing it would generate flaky CI.
- [x] `pytest` passes including the slow-marked calibration tests
      (`67 passed`, including 3 calibrated similarity checks).
- [x] `scipy.signal.check_NOLA(window, n_fft, n_fft - hop_length)` returns
      `True` for the default config and is asserted at startup
      (`SynthesisConfig.__post_init__`).
- [x] No module imports another module's private (`_`-prefixed) functions.
      (Cross-module helpers `image_row_frequencies`, `expected_length`,
      `normalize_peak`, `pixel_to_magnitude`, `resample_to_linear_bins`
      are all part of `synthesis.py`'s public surface.)
- [x] No use of `Any` typing in `synthesis.py` public signatures.

### Acceptance proof — captured 2026-04-28 (darwin arm64, Python 3.13)

```
$ source .venv/bin/activate

# [1] editable install
$ pip install -e ".[dev]"
$ python -c "import spectrogram_of_anything; print('importable: ok')"
importable: ok

# [2] sxa happy path
$ sxa examples/sample_inputs/checkerboard.png \
      --out  /tmp/accept_checkerboard.wav \
      --spec /tmp/accept_checkerboard.spec.png
wav  : /tmp/accept_checkerboard.wav
spec : /tmp/accept_checkerboard.spec.png
score: +0.6045

# [3] calibrated thresholds (slow tests)
$ pytest -m slow tests/test_calibration.py
3 passed in 5.00s

# [4] PCM_16-quantized determinism
$ sxa examples/sample_inputs/checkerboard.png --no-spec --out /tmp/d1.wav --quiet
$ sxa examples/sample_inputs/checkerboard.png --no-spec --out /tmp/d2.wav --quiet
$ python -c "import soundfile as sf, numpy as np; \
             a,_=sf.read('/tmp/d1.wav', dtype='int16'); \
             b,_=sf.read('/tmp/d2.wav', dtype='int16'); \
             print('int16 array_equal:', np.array_equal(a,b))"
int16 array_equal: True

# [5] full test suite
$ pytest
67 passed in 7.00s

# [6] check_NOLA at startup
$ python -c "import scipy.signal as s; print(s.check_NOLA('hann',2048,1536))"
True

# [7] no cross-module private imports
$ grep -rn 'from .* import _' src tests | grep -v __pycache__
(no matches)

# [8] no Any in synthesis.py public signatures
$ grep -nE '^def [a-z]' src/spectrogram_of_anything/synthesis.py | grep -i Any
(no matches)
```

`make install && make test-all && make examples` is the umbrella reproducer
of [1], [3], [5] together with the regeneration of every output under
`examples/outputs/`.

---

## 17. References

- Griffin, D., & Lim, J. (1984). *Signal estimation from modified short-time
  Fourier transform.* IEEE Trans. Acoustics, Speech, and Signal Processing
  32(2), 236–243.
- Perraudin, N., Balazs, P., & Søndergaard, P. L. (2013). *A fast Griffin-Lim
  algorithm.* IEEE WASPAA 2013.
- Smith, J. O. *Spectral Audio Signal Processing*, Stanford CCRMA — chapters
  on STFT and Constant-Overlap-Add.
- librosa documentation: `librosa.griffinlim`, `librosa.stft`,
  `librosa.feature.inverse.mel_to_audio`.
- ARSS — *Analysis & Resynthesis Sound Spectrograph* (open-source reference
  implementation of sine and noise synthesis modes).
- Coagula and Photosounder — historical reference implementations of
  additive image-to-sound synthesis.
- Aphex Twin, *Equation* (1999) — well-known prior art for embedded-image
  spectrograms; legible only on a logarithmic frequency scale, motivating
  the default `freq_scale="log2"`.

---

## 18. Implementation prompts (operationalization)

This section operationalizes the architecture into a sequence of self-
contained prompts. Each prompt, when fed to a capable coding agent (e.g.
Claude Code) with this repository as the working directory, drives the
implementation of one cohesive deliverable. Prompts are ordered by build
dependency — do not reorder. After each prompt completes, run the stated
verification command before moving to the next.

### 18.0 Universal preamble (apply to every prompt below)

Prepend this preamble verbatim to every prompt in §18.1 – §18.10 unless
the prompt overrides it explicitly:

> You are implementing the `spectrogram-of-anything` project. **Before
> writing any code**, read `architecture.md` in its entirety, then re-read
> the specific sections cited in the task below. Treat `architecture.md`
> as the authoritative specification — if your understanding conflicts
> with it, the document wins; if the document is ambiguous, stop and ask.
>
> Hard rules for this repo:
> 1. **Never** install Python packages with `--break-system-packages` or
>    `sudo pip`. Always work inside `.venv/` (created in §18.1). If the
>    venv is missing, create it before installing anything.
> 2. Pull every default value, parameter name, and equation from
>    `SynthesisConfig` (§5) or the cited section. Do not invent defaults.
> 3. Pure functions only in `synthesis.py`, `image_io.py`, `verify.py` —
>    no module-level state, no implicit I/O, no global config.
> 4. Type-annotate every public function with concrete types (no `Any` in
>    public signatures, per §16).
> 5. No module imports another module's private (`_`-prefixed) helpers.
> 6. Write code, not commentary. Docstrings only where the *why* is
>    non-obvious. No "# this function does X" comments.
> 7. Run the verification command at the end of the task and report its
>    output verbatim. If it fails, fix the root cause — do not weaken the
>    test, do not skip it, do not catch-and-swallow.

### 18.1 Project scaffolding and environment

> **Goal:** stand up the empty package structure, virtual environment,
> dependency pins, and CI-ready entry point so every later prompt has a
> stable substrate.
>
> **Read first:** §3 (repository layout), §3.2 (dependencies), §13 (CLI
> entry point declaration in `pyproject.toml`).
>
> **Do:**
> 1. Create `.venv` with `python3 -m venv .venv`. Activate it for all
>    subsequent installs in this prompt.
> 2. Create `pyproject.toml` with: `[project]` metadata, dependency pins
>    from §3.2 (use `>=` lower bounds, no upper bounds), `[project.scripts]
>    sxa = "spectrogram_of_anything.cli:main"`, a `[project.optional-
>    dependencies]` `dev` group with `pytest`, `pytest-cov`, `scikit-image`,
>    and a `[tool.pytest.ini_options]` block registering the `slow` marker.
> 3. Create the directory tree exactly as in §3 — empty `__init__.py`
>    files in `src/spectrogram_of_anything/`, `tests/`, `tests/fixtures/`,
>    `examples/sample_inputs/`. Stub each source module listed in §3 with
>    a single-line module docstring quoting its responsibility from the
>    file tree comment.
> 4. Create `.gitignore` covering `.venv/`, `__pycache__/`, `*.egg-info/`,
>    `.pytest_cache/`, `dist/`, `build/`, generated `*.wav` and
>    `*.spec.png` outputs in `examples/`.
> 5. Create a minimal `README.md` (≤ 40 lines) with: one-paragraph
>    description, install command (`pip install -e ".[dev]"` from inside
>    the venv), one-line CLI example, link to `architecture.md` for
>    everything else.
> 6. Run `pip install -e ".[dev]"` inside `.venv`. Confirm import:
>    `python -c "import spectrogram_of_anything; print('ok')"`.
>
> **Verification:**
> ```
> source .venv/bin/activate && pip install -e ".[dev]" && \
>   python -c "import spectrogram_of_anything; print('ok')" && \
>   pytest --collect-only -q
> ```
> Expected: `ok` printed, `pytest` reports zero tests collected without
> errors.

### 18.2 Configuration module (`config.py`)

> **Goal:** the immutable `SynthesisConfig` dataclass, exactly as
> specified.
>
> **Read first:** §5 (full dataclass definition), §16 (NOLA-at-startup
> assertion).
>
> **Do:**
> 1. Implement `SynthesisConfig` as a `@dataclass(frozen=True)` with
>    every field, type, and default from §5 — verbatim. Use
>    `typing.Literal` for the constrained string fields.
> 2. Add a `__post_init__` that calls `scipy.signal.check_NOLA(window,
>    n_fft, n_fft - hop_length)` and raises `ValueError` with a clear
>    message if it returns `False`. This is the §16 startup assertion.
> 3. Add a `with_overrides(**kwargs) -> SynthesisConfig` helper that
>    returns a new config with the given fields replaced (use
>    `dataclasses.replace`). The CLI in §18.9 will use this for
>    `--config KEY=VAL`.
> 4. Write `tests/test_config.py` covering: defaults match §5, frozen-ness
>    raises `FrozenInstanceError` on attribute assignment, NOLA assertion
>    catches a deliberately bad config (e.g. `hop_length = n_fft`).
>
> **Verification:** `pytest tests/test_config.py -v` — all green.

### 18.3 Image I/O module (`image_io.py`)

> **Goal:** PNG → preprocessed `float32` array ready for synthesis.
>
> **Read first:** §6 (both `load_image` and `preprocess_image`, including
> the load-bearing step ordering and the BT.709 vs BT.601 note).
>
> **Do:**
> 1. Implement `load_image(path: str | Path) -> np.ndarray` per §6.1,
>    handling `"P"` (palettized), `"RGBA"`/`"LA"` (alpha composite over
>    opaque white), and `"RGB"`/`"L"` modes. Return `np.ndarray[uint8]`
>    of shape `(H, W)`.
> 2. Implement `preprocess_image(img, config) -> np.ndarray` per §6.2 —
>    five steps in stated order: optional invert, Lanczos resize to
>    `(target_rows, target_cols)`, normalize to `[0, 1]` `float32`,
>    gamma, vertical flip. Honor `config.resample_filter`.
> 3. Add 3 fixtures in `tests/fixtures/`: `gray_8x8.png` (a luminance
>    gradient), `rgba_with_alpha_4x4.png` (transparency), `palette_p_4x4.png`
>    (mode `"P"`). Generate them in a `conftest.py` fixture function so
>    they are deterministic and version-controlled.
> 4. Write `tests/test_image_io.py` covering: shape after resize matches
>    `(target_rows, target_cols)`; alpha-composite produces white where
>    the source was transparent; vertical flip — assert
>    `out[0, :].mean() > out[-1, :].mean()` when input has bright top;
>    `invert_intensity=True` inverts; gamma `> 1` darkens midtones.
>
> **Verification:** `pytest tests/test_image_io.py -v` — all green.

### 18.4 Synthesis core (`synthesis.py`)

> **Goal:** the `image_to_waveform` function and its five private stages.
>
> **Read first:** §7 in full (every subsection), §2.3 (Griffin–Lim math),
> §2.4 (COLA), §11 (limitations — informs which artifacts are expected
> and not bugs).
>
> **Do:**
> 1. Implement `image_to_waveform(image, config) -> np.ndarray` as the
>    public entry. Body is a clean five-step pipeline, each step a
>    private helper named `_pixel_to_magnitude`, `_resample_to_linear_bins`,
>    `_phase_recover_and_istft`, `_normalize_peak`, plus the one-liner
>    return.
> 2. **§7.1 — `_pixel_to_magnitude`:** apply the dB curve exactly as
>    written, with the two-clamp ordering (pixel clip → magnitude floor).
> 3. **§7.2 — `_resample_to_linear_bins`:** implement direct
>    interpolation between log-spaced image rows and linear FFT bins.
>    Vectorize across the time axis — no Python loop over `c`. Reserve
>    DC and the top-2 Nyquist bins. Support all three `freq_scale` values
>    via a small dispatch (`log2`, `linear`, `mel` with the HTK formula).
>    Factor the row-frequency calculation into a private
>    `_image_row_frequencies(config) -> np.ndarray` so §7.5 verification
>    and §10 additive can reuse it.
> 4. **§7.3 — `_phase_recover_and_istft`:** branch on
>    `config.synth_mode`. `"griffin_lim"` → `librosa.griffinlim` with the
>    exact kwargs from §7.3 Branch A and `length = (target_cols - 1) *
>    hop_length`. `"random_phase"` → seeded RNG + `scipy.signal.istft`
>    per §7.3 Branch B. `"additive"` → raise `NotImplementedError(
>    "additive mode lives in additive.py — see §10")` (wired in §18.7).
> 5. **§7.4 — `_normalize_peak`:** peak-normalize to
>    `10 ** (config.peak_dbfs / 20)`. Skip if peak is zero.
> 6. Write `tests/test_synthesis.py` covering: pixel→magnitude curve at
>    `p ∈ {0, 0.5, 1}` matches the equation to 1e-6; row-frequency helper
>    returns `freq_min_hz` at `r=0` and `freq_max_hz` at `r=target_rows-1`
>    for `log2`; bin-mapping never writes to DC or the top 2 bins;
>    waveform length equals `(target_cols - 1) * hop_length` exactly;
>    determinism — same input + same `random_seed` → identical output
>    array (`np.array_equal`); peak after normalization matches target to
>    1e-6.
>
> **Verification:** `pytest tests/test_synthesis.py -v` — all green. Total
> wall time should be under 30 seconds at default `n_iter=64` on the
> small test arrays.

### 18.5 Audio I/O module (`audio_io.py`)

> **Goal:** WAV write with the configured bit depth.
>
> **Read first:** §8.
>
> **Do:**
> 1. Implement `write_wav(path, y, config)` per §8 — single function,
>    delegate to `soundfile.write` with the subtype from
>    `config.bit_depth`.
> 2. Write `tests/test_audio_io.py`: round-trip a known waveform through
>    `PCM_16` and assert max abs sample diff `≤ 1/32767` (one quantum);
>    round-trip through `FLOAT` and assert exact equality.
>
> **Verification:** `pytest tests/test_audio_io.py -v` — all green.

### 18.6 Verification module (`verify.py`)

> **Goal:** verification spectrogram render + similarity metric.
>
> **Read first:** §9 (both subsections), §7.2 (the bin-mapping helper to
> reuse).
>
> **Do:**
> 1. Implement `render_spectrogram(y, config, out_path) -> np.ndarray`
>    per §9.1. Return the dB-magnitude array. Use `librosa.display.specshow`
>    with the exact kwargs in §9.1. Set `matplotlib` backend to `"Agg"`
>    at import time so it works in headless CI.
> 2. Implement `similarity_score(image, spectrogram_db, config) -> float`
>    per §9.2. Reuse the row-frequency helper from §18.4. Default metric
>    is 2-D Pearson correlation (no extra dep). If `scikit-image` is
>    importable, use SSIM instead and gate via a `metric` kwarg
>    defaulting to `"auto"`.
> 3. Write `tests/test_verify.py`: feed `render_spectrogram` a known
>    sine tone and assert the returned dB-magnitude has its peak at the
>    expected bin (within ±1 bin); `similarity_score` returns `≥ 0.95`
>    when the input image and the spectrogram are derived from the same
>    array (sanity ceiling).
>
> **Verification:** `pytest tests/test_verify.py -v` — all green.

### 18.7 Public API + convenience entry (`__init__.py`)

> **Goal:** stitch the modules together behind the `synthesize()`
> wrapper exactly as §4 prescribes.
>
> **Read first:** §4 in full (the code block is normative — copy it
> faithfully).
>
> **Do:**
> 1. Implement `__init__.py` with `SynthesisResult`, `synthesize`, and
>    the `__all__` list, exactly as in §4.
> 2. Add `tests/test_api.py` covering: `synthesize` end-to-end on a
>    fixture PNG returns a `SynthesisResult` with non-None `waveform`,
>    `wav_path` exists on disk after call, `spec_path` is `None` when
>    omitted, `similarity` is a float in `[-1, 1]` when spec is rendered.
>
> **Verification:** `pytest tests/test_api.py -v` — all green.

### 18.8 Optional additive synth (`additive.py`)

> **Goal:** the documented extension, wired through the existing public
> surface so users can opt in via `synth_mode="additive"`.
>
> **Read first:** §10.
>
> **Do:**
> 1. Implement `image_to_waveform_additive(image, config) -> np.ndarray`
>    per the §10 sketch. Vectorize the per-row sine generation — do not
>    nest Python loops. Reuse `_image_row_frequencies` from §18.4.
> 2. In `synthesis.py`, replace the `NotImplementedError` branch with a
>    delegation to `additive.image_to_waveform_additive`.
> 3. Add a `tests/test_additive.py` test: synthesize a single bright
>    horizontal line and assert the resulting waveform's STFT has its
>    peak at the corresponding frequency bin.
>
> **Verification:** `pytest tests/test_additive.py -v` — all green.

### 18.9 CLI (`cli.py`)

> **Goal:** the `sxa` command line tool exactly as §13 specifies.
>
> **Read first:** §13.
>
> **Do:**
> 1. Implement `main()` with `argparse`. Wire all flags from §13:
>    positional `INPUT_PNG`; `--out`, `--spec`, `--no-spec`, `--seed`,
>    `--quiet`, repeatable `--config KEY=VAL`.
> 2. Implement `--config KEY=VAL` parsing with type coercion against
>    `SynthesisConfig` field types — use `dataclasses.fields()` to
>    discover types. Coerce `int`, `float`, `bool` (`"true"`/`"false"`
>    case-insensitive), and the `Literal` choices. Reject unknown keys
>    with exit code `1` and a clear message naming the offending key.
> 3. Wire exit codes per §13: `0` success, `1` user error (invalid
>    config, missing input file), `2` runtime failure (catch
>    `RuntimeError`/`ValueError` from synthesis layer only — do not
>    blanket-catch `Exception`).
> 4. Print the similarity score and output paths on success unless
>    `--quiet`.
> 5. Add `tests/test_cli.py`: invoke `main()` via `subprocess` (or by
>    monkeypatching `sys.argv` and calling `main` directly) on a
>    fixture PNG, assert exit code `0`, assert outputs exist; second
>    test for `--config sample_rate=44100` parses and propagates;
>    third test for an unknown config key returning exit code `1`.
>
> **Verification:** from a fresh shell, `source .venv/bin/activate && sxa
> tests/fixtures/gray_8x8.png --out /tmp/t.wav --spec /tmp/t.spec.png` —
> exit 0, both files exist, similarity score printed.

### 18.10 Calibration, examples, and acceptance

> **Goal:** turn the v1 implementation into a finished product — bundled
> example inputs, measured similarity thresholds, all §16 acceptance
> boxes ticked.
>
> **Read first:** §9.2 (provisional thresholds), §14 (test layout, slow
> marker), §16 (acceptance checklist, in full).
>
> **Do:**
> 1. Place real example inputs at `examples/sample_inputs/checkerboard.png`
>    (procedurally generate an 8×8 checker, scaled to 512×512 nearest
>    neighbor, written via Pillow), `examples/sample_inputs/face.png`
>    (a Creative Commons / public-domain headshot — if none is bundled
>    with the repo's licence terms, generate a recognizable synthetic
>    "face" using simple Pillow drawing primitives — eyes, nose, mouth
>    on a circle, on a 512×512 canvas), and `examples/sample_inputs/
>    text.png` (the word "HELLO" rendered with Pillow's default font on
>    a 512×512 canvas). Commit them to the repo.
> 2. Run the full pipeline on each example with default config. Record
>    the actual similarity scores. Tighten the §9.2 / §14 thresholds in
>    `tests/test_synthesis.py` to `measured - 0.05` (5-point safety
>    margin), tagged `@pytest.mark.slow`. Update §9.2 in
>    `architecture.md` to replace the "TO BE CALIBRATED" provisional
>    values with the measured baselines and the chosen thresholds, with
>    a one-sentence note recording the date and machine (`darwin
>    arm64`).
> 3. Write a `Makefile` (or `justfile`) with targets: `install` (creates
>    venv, installs `[dev]`), `test` (`pytest -m "not slow"`), `test-all`
>    (`pytest`), `lint` (a single `python -m compileall src tests`),
>    `examples` (run `sxa` over each fixture in `examples/sample_inputs/`
>    writing into `examples/outputs/`), `clean`.
> 4. Walk the §16 checklist top to bottom. For every box: either tick
>    it with the command that proves it, or fix the gap. Do not mark a
>    box without proof. Append the proof commands at the bottom of §16
>    as a fenced code block titled "Acceptance proof — captured
>    YYYY-MM-DD".
>
> **Verification:**
> ```
> make install && make test-all && make examples
> ```
> Expected: full test suite green including slow tests; six output
> files generated under `examples/outputs/` (three `.wav` + three
> `.spec.png`); no warnings printed by `pytest`.

### 18.11 Optional polish (only after §18.10 passes)

A finished product, not a hardened one. If the user asks for production
hardening, the following are good follow-ups — but do not ship them in
v1 unless requested:

> - Add `ruff` + `mypy` and a pre-commit config; gate `make lint` on them.
> - Add GitHub Actions CI running `make test-all` on macOS and Linux,
>   Python 3.11 / 3.12 / 3.13.
> - Add a `--profile` flag printing per-stage wall-time budgets from §15.
> - Replace `librosa.griffinlim` with a hand-rolled FGLA loop inside
>   `synthesis.py` to drop the librosa dependency (large win on import
>   time and install size; faithful to the equation in §2.3).

### 18.12 Operating these prompts

- Run prompts in order. **Do not skip 18.1** — every later prompt
  assumes a working venv and editable install.
- One prompt per agent invocation is the intended granularity. Each
  prompt is sized for a single coherent context window.
- If a prompt's verification fails, fix forward inside the same prompt.
  Only proceed to the next prompt when the current verification is
  green.
- The final state after §18.10 is what §16 calls "v1 complete." Anything
  past that is §18.11 territory and explicitly user-driven.

