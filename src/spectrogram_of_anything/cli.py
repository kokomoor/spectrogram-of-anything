"""``sxa`` command-line entry point.

Exit codes:
    0 - success
    1 - user error (missing file, invalid config, unknown key)
    2 - runtime failure inside the synthesis layer
"""

from __future__ import annotations

import argparse
import dataclasses
import sys
import typing
from pathlib import Path
from typing import Any, Optional, Sequence, get_args, get_origin

from . import SynthesisResult, synthesize
from .config import SynthesisConfig


_BOOL_TRUE = {"true", "1", "yes", "y", "on"}
_BOOL_FALSE = {"false", "0", "no", "n", "off"}


def _coerce_value(field: dataclasses.Field, raw: str) -> Any:
    """Coerce a CLI string to the dataclass field's annotated type."""
    target = field.type
    # resolve string forward-refs
    if isinstance(target, str):
        target = typing.get_type_hints(SynthesisConfig).get(field.name, target)

    origin = get_origin(target)
    if origin is typing.Literal:
        choices = get_args(target)
        if raw not in choices:
            raise ValueError(
                f"{field.name}: {raw!r} is not one of {list(choices)}"
            )
        return raw

    if target is bool:
        low = raw.lower()
        if low in _BOOL_TRUE:
            return True
        if low in _BOOL_FALSE:
            return False
        raise ValueError(
            f"{field.name}: {raw!r} is not a valid bool "
            f"(use true/false, yes/no, on/off, 1/0)"
        )
    if target is int:
        return int(raw)
    if target is float:
        return float(raw)
    if target is str:
        return raw
    raise ValueError(f"{field.name}: unsupported type {target!r}")


def _parse_overrides(pairs: Sequence[str]) -> dict[str, Any]:
    """Parse a list of ``KEY=VAL`` strings into a kwargs dict for SynthesisConfig."""
    valid_fields = {f.name: f for f in dataclasses.fields(SynthesisConfig)}
    overrides: dict[str, Any] = {}
    for pair in pairs:
        if "=" not in pair:
            raise ValueError(f"--config expects KEY=VAL, got {pair!r}")
        key, _, raw = pair.partition("=")
        key = key.strip()
        if key not in valid_fields:
            raise ValueError(
                f"unknown config key {key!r}; valid keys: "
                f"{', '.join(sorted(valid_fields))}"
            )
        overrides[key] = _coerce_value(valid_fields[key], raw)
    return overrides


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="sxa",
        description=(
            "Convert a PNG image into a WAV whose spectrogram resembles it, "
            "and render a verification spectrogram alongside."
        ),
    )
    p.add_argument("input_png", type=Path, help="path to input .png")
    p.add_argument("--out", type=Path, default=None, help="output .wav path")
    p.add_argument(
        "--spec", type=Path, default=None,
        help="output verification spectrogram .png path",
    )
    p.add_argument(
        "--no-spec", action="store_true",
        help="skip verification spectrogram rendering",
    )
    p.add_argument(
        "--seed", type=int, default=None,
        help="shorthand for --config random_seed=N",
    )
    p.add_argument(
        "--banner", action="store_true",
        help="render the verification spectrogram at LinkedIn-banner "
             "aspect (1584x396); shorthand for "
             "--config verify_layout=linkedin_banner",
    )
    p.add_argument(
        "--title", default=None,
        help="custom spectrogram title (shorthand for --config verify_title=...)",
    )
    p.add_argument(
        "--subtitle", default=None,
        help="custom subtitle line; defaults to the repo URL "
             "(shorthand for --config verify_subtitle=...)",
    )
    p.add_argument(
        "--theme", choices=("light", "dark"), default=None,
        help="verification spectrogram color theme (default: dark)",
    )
    p.add_argument(
        "--config", action="append", default=[], metavar="KEY=VAL",
        help="override a SynthesisConfig field; repeatable",
    )
    p.add_argument("--quiet", action="store_true", help="suppress progress output")
    return p


def _resolve_paths(
    input_png: Path,
    out: Optional[Path],
    spec: Optional[Path],
    no_spec: bool,
) -> tuple[Path, Optional[Path]]:
    wav_path = out if out is not None else input_png.with_suffix(".wav")
    if no_spec:
        return wav_path, None
    spec_path = spec if spec is not None else input_png.with_suffix(".spec.png")
    return wav_path, spec_path


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if not args.input_png.exists():
        print(f"sxa: input not found: {args.input_png}", file=sys.stderr)
        return 1
    if args.input_png.suffix.lower() != ".png":
        print(
            f"sxa: input must be a .png file (got {args.input_png.suffix!r})",
            file=sys.stderr,
        )
        return 1

    try:
        overrides = _parse_overrides(args.config)
        if args.seed is not None:
            overrides["random_seed"] = args.seed
        if args.banner:
            overrides.setdefault("verify_layout", "linkedin_banner")
        if args.title is not None:
            overrides.setdefault("verify_title", args.title)
        if args.subtitle is not None:
            overrides.setdefault("verify_subtitle", args.subtitle)
        if args.theme is not None:
            overrides.setdefault("verify_theme", args.theme)
        cfg = SynthesisConfig(**overrides) if overrides else SynthesisConfig()
    except (TypeError, ValueError) as exc:
        print(f"sxa: configuration error: {exc}", file=sys.stderr)
        return 1

    wav_path, spec_path = _resolve_paths(
        args.input_png, args.out, args.spec, args.no_spec
    )

    try:
        result: SynthesisResult = synthesize(
            args.input_png, wav_path, spec_path, config=cfg
        )
    except (RuntimeError, ValueError) as exc:
        print(f"sxa: synthesis failed: {exc}", file=sys.stderr)
        return 2

    if not args.quiet:
        print(f"wav  : {result.wav_path}")
        if result.spec_path is not None:
            print(f"spec : {result.spec_path}")
        if result.similarity is not None:
            print(f"score: {result.similarity:+.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
