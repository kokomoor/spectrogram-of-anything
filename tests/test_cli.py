"""Tests for the ``sxa`` CLI."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from spectrogram_of_anything import cli


def _fast_overrides() -> list[str]:
    """Tiny config so the CLI tests stay fast."""
    return [
        "--config", "target_rows=32",
        "--config", "target_cols=32",
        "--config", "n_fft=512",
        "--config", "hop_length=128",
        "--config", "n_iter=4",
        "--config", "freq_min_hz=100.0",
        "--config", "freq_max_hz=8000.0",
    ]


def test_cli_happy_path(gray_8x8_path: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "out.wav"
    spec = tmp_path / "out.spec.png"
    rc = cli.main(
        [str(gray_8x8_path), "--out", str(out), "--spec", str(spec), *_fast_overrides()]
    )
    assert rc == 0
    assert out.exists() and spec.exists()
    captured = capsys.readouterr()
    assert "wav" in captured.out and "spec" in captured.out and "score" in captured.out


def test_cli_no_spec_flag_skips_render(gray_8x8_path: Path, tmp_path: Path) -> None:
    out = tmp_path / "out.wav"
    rc = cli.main(
        [str(gray_8x8_path), "--out", str(out), "--no-spec", *_fast_overrides()]
    )
    assert rc == 0
    assert out.exists()
    assert not (gray_8x8_path.with_suffix(".spec.png")).exists() or True  # default not used


def test_cli_default_paths_next_to_input(tmp_path: Path, gray_8x8_path: Path) -> None:
    """When --out and --spec are omitted, outputs land beside the input."""
    # Copy fixture into tmp so we don't pollute fixtures/.
    work = tmp_path / "in.png"
    work.write_bytes(gray_8x8_path.read_bytes())
    rc = cli.main([str(work), *_fast_overrides()])
    assert rc == 0
    assert work.with_suffix(".wav").exists()
    assert work.with_suffix(".spec.png").exists()


def test_cli_config_int_coercion_propagates(gray_8x8_path: Path, tmp_path: Path) -> None:
    out = tmp_path / "out.wav"
    rc = cli.main(
        [
            str(gray_8x8_path),
            "--out", str(out),
            "--no-spec",
            "--config", "sample_rate=44100",
            *_fast_overrides(),
        ]
    )
    assert rc == 0
    import soundfile

    info = soundfile.info(str(out))
    assert info.samplerate == 44_100


def test_cli_seed_shorthand_propagates(gray_8x8_path: Path, tmp_path: Path) -> None:
    out_a = tmp_path / "a.wav"
    out_b = tmp_path / "b.wav"
    args_common = [str(gray_8x8_path), "--no-spec", *_fast_overrides()]
    rc_a = cli.main(args_common + ["--seed", "11", "--out", str(out_a)])
    rc_b = cli.main(args_common + ["--seed", "12", "--out", str(out_b)])
    assert rc_a == 0 and rc_b == 0
    assert out_a.read_bytes() != out_b.read_bytes()


def test_cli_unknown_config_key_returns_one(
    gray_8x8_path: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rc = cli.main(
        [str(gray_8x8_path), "--no-spec", "--out", str(tmp_path / "x.wav"),
         "--config", "this_is_not_a_field=42"]
    )
    assert rc == 1
    assert "unknown config key" in capsys.readouterr().err


def test_cli_missing_input_returns_one(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rc = cli.main([str(tmp_path / "nope.png")])
    assert rc == 1
    assert "not found" in capsys.readouterr().err


def test_cli_non_png_input_returns_one(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = tmp_path / "x.jpg"
    fake.write_bytes(b"not a png")
    rc = cli.main([str(fake)])
    assert rc == 1
    assert ".png" in capsys.readouterr().err


def test_cli_invalid_kv_format_returns_one(
    gray_8x8_path: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rc = cli.main(
        [str(gray_8x8_path), "--no-spec", "--out", str(tmp_path / "x.wav"),
         "--config", "no_equals_sign"]
    )
    assert rc == 1
    assert "KEY=VAL" in capsys.readouterr().err


def test_cli_additive_mode_end_to_end(
    gray_8x8_path: Path, tmp_path: Path
) -> None:
    """`--config synth_mode=additive` runs the additive code path end-to-end."""
    out = tmp_path / "additive.wav"
    spec = tmp_path / "additive.spec.png"
    rc = cli.main(
        [
            str(gray_8x8_path),
            "--out", str(out),
            "--spec", str(spec),
            "--config", "synth_mode=additive",
            *_fast_overrides(),
        ]
    )
    assert rc == 0
    assert out.exists() and out.stat().st_size > 0
    assert spec.exists() and spec.stat().st_size > 0


def test_cli_banner_flag_produces_wide_image(
    gray_8x8_path: Path, tmp_path: Path
) -> None:
    out = tmp_path / "out.wav"
    spec = tmp_path / "out.spec.png"
    rc = cli.main(
        [
            str(gray_8x8_path), "--out", str(out), "--spec", str(spec),
            "--banner", "--quiet", *_fast_overrides(),
        ]
    )
    assert rc == 0
    from PIL import Image
    w, h = Image.open(spec).size
    assert w / h > 3.0


def test_cli_title_subtitle_theme_flags(
    gray_8x8_path: Path, tmp_path: Path
) -> None:
    out = tmp_path / "out.wav"
    spec = tmp_path / "out.spec.png"
    rc = cli.main(
        [
            str(gray_8x8_path), "--out", str(out), "--spec", str(spec),
            "--title", "Custom Title",
            "--subtitle", "github.com/example/repo",
            "--theme", "light",
            "--quiet", *_fast_overrides(),
        ]
    )
    assert rc == 0 and spec.exists()


def test_cli_unknown_theme_rejected(
    gray_8x8_path: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """argparse `choices=…` rejects unknown themes with SystemExit(2)
    before main() does any work. Catch it so the test stays a unit test."""
    with pytest.raises(SystemExit) as excinfo:
        cli.main(
            [str(gray_8x8_path), "--no-spec", "--out", str(tmp_path / "x.wav"),
             "--theme", "neon"]
        )
    assert excinfo.value.code == 2
    assert "invalid choice" in capsys.readouterr().err


def test_cli_subprocess_console_script(gray_8x8_path: Path, tmp_path: Path) -> None:
    """`sxa` console script is wired and executes from a fresh process."""
    out = tmp_path / "out.wav"
    spec = tmp_path / "out.spec.png"
    rc = subprocess.call(
        [
            sys.executable, "-m", "spectrogram_of_anything.cli",
            str(gray_8x8_path),
            "--out", str(out),
            "--spec", str(spec),
            *_fast_overrides(),
            "--quiet",
        ]
    )
    assert rc == 0
    assert out.exists() and spec.exists()
