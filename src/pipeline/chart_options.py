"""Backend and QA choices shared by the lightweight CLI and inference."""

from __future__ import annotations

import argparse
from typing import Literal, get_args

DEFAULT_MUSCRIPTOR_SELECTION = "auto"
SUPPORTED_MUSCRIPTOR_MODELS: tuple[str, ...] = ("large", "medium", "small")
MUSCRIPTOR_MODEL_CHOICES = ("auto", "muscriptor_lora", *SUPPORTED_MUSCRIPTOR_MODELS)
VALID_CORROBORATORS: tuple[str, ...] = ("auto", "muscriptor", "yourmt3", "off")
FRONTIER_PROVIDERS = ("openai", "gemini", "anthropic")
VALID_QA_MODES: tuple[str, ...] = ("none", "local", "frontier", "both")

ChartPreset = Literal["default", "fast", "low_vram", "full_band"]
StemSeparator = Literal["auto", "roformer", "demucs", "stem_fission", "none"]
SEPARATOR_CHOICES: tuple[str, ...] = get_args(StemSeparator)
PitchBackend = Literal["tart", "muscriptor_lora"]
ChartCorroborator = Literal["auto", "muscriptor", "yourmt3", "off"]

BUILTIN_PRESETS: tuple[str, ...] = get_args(ChartPreset)


def split_exporters(value: str) -> tuple[str, ...]:
    """Parse the comma-separated export format list from CLI or form data."""
    return tuple(item.strip() for item in value.split(","))


def add_pipeline_arguments(parser: argparse.ArgumentParser) -> None:
    """Expose the same preset configuration on song and long-recording commands."""
    from pathlib import Path

    parser.add_argument(
        "--preset", choices=BUILTIN_PRESETS, help="Apply a built-in pipeline preset."
    )
    parser.add_argument(
        "--pipeline-config", type=Path, help="Read overrides from a local YAML file."
    )
    parser.add_argument(
        "--exporters",
        type=split_exporters,
        metavar="FORMATS",
        help="Comma-separated exporters, e.g. feedpak,musicxml,gp5.",
    )
