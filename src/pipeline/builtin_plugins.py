"""Lightweight inventory of built-in pipeline models and formats."""

from __future__ import annotations

import os
from collections.abc import Callable
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path
from shutil import which
from typing import Any

from src.audio.stem_fission_runner import available as stem_fission_available
from src.config import resolve_models_dir, resolve_tart_trial
from src.pipeline.registry import PipelineRegistry
from src.utils.model_bootstrap import MODEL_SPECS


def _factory(module: str, symbol: str, *args: str) -> Callable[[], Any]:
    def create() -> Any:
        return getattr(import_module(f"src.pipeline.stages.{module}"), symbol)(*args)

    return create


def _separator_runtime() -> bool:
    from src.config import get_env
    from src.utils.separator_check import separator_problems

    if get_env("SEPARATOR_PYTHON"):
        return not separator_problems(resolve_models_dir())
    return find_spec("audio_separator") is not None


def _has(*ids: str) -> bool:
    root = resolve_models_dir()
    return all(
        (root / spec.rel_path).is_file() for spec in MODEL_SPECS if spec.id in ids
    )


def tart_runtime_available() -> bool:
    """Report whether a native or legacy TART runtime is provisioned."""
    trial = resolve_tart_trial()
    interpreter = "env/Scripts/python.exe" if os.name == "nt" else "env/bin/python"
    return find_spec("transformers") is not None or (
        (trial / interpreter).is_file() and (trial / "upstream/predict.py").is_file()
    )


def _has_tart() -> bool:
    return _has("tart_stage1", "tart_audiofret") and tart_runtime_available()


def _has_muscriptor() -> bool:
    return _has("muscriptor_lora_v3_1200") and bool(which("uvx") or which("muscriptor"))


def _has_yourmt3() -> bool:
    return _has("yourmt3") and find_spec("mt3_infer") is not None


def _has_dual_guitar_pit() -> bool:
    return (
        resolve_models_dir() / "tart-finetuned" / "dual_guitar_pit_separator.pt"
    ).is_file()


def register_builtins(registry: PipelineRegistry) -> None:
    """Register the standard models without importing their inference runtimes."""
    registry.register_ingestor(
        "local_audio",
        _factory("ingest", "LocalAudioIngestor"),
        description="Local PCM work mix",
        readiness=lambda: find_spec("soundfile") is not None,
    )
    registry.register_separator(
        "bs_roformer",
        _factory("separation", "RoformerSeparator"),
        description="BS-Roformer",
        readiness=lambda: (_has("bs_roformer_sw") and _separator_runtime()),
    )
    registry.register_separator(
        "stem_fission",
        _factory("separation", "StemFissionSeparator"),
        description="Stem Fission Large (highest) + BS-Roformer",
        readiness=lambda: stem_fission_available()
        and _has("bs_roformer_sw")
        and _separator_runtime(),
    )
    registry.register_separator(
        "htdemucs_6s",
        _factory("separation", "DemucsSeparator"),
        description="Demucs (6 stems)",
        readiness=lambda: find_spec("demucs") is not None,
    )
    registry.register_separator(
        "none",
        _factory("separation", "MixSeparator"),
        description="Off",
        readiness=lambda: True,
    )
    registry.register_separator(
        "dual_guitar_pit",
        _factory("separation", "DualGuitarPitSeparator"),
        description="Score-conditioned dual-guitar PIT separation (prototype)",
        readiness=_has_dual_guitar_pit,
    )
    registry.register_pitch_transcriber(
        "tart",
        _factory("pitch_backends", "TartTranscriber"),
        description="TART Stage-1",
        readiness=_has_tart,
    )
    registry.register_pitch_transcriber(
        "kong_stage1",
        _factory("pitch_backends", "StageOneTranscriber"),
        description="Kong Stage-1 (pitch only)",
        readiness=lambda: _has("tart_stage1"),
    )
    registry.register_pitch_transcriber(
        "muscriptor_lora",
        _factory("pitch_backends", "TartTranscriber", "muscriptor_lora"),
        description="MuScriptor LoRA",
        readiness=lambda: _has_tart() and _has_muscriptor(),
    )
    registry.register_pitch_transcriber(
        "guitar_tab_crnn",
        _factory("pitch_backends", "CrnnTranscriber"),
        description="GuitarTabCRNN",
        readiness=lambda: bool(
            (path := os.environ.get("CRNN_CHECKPOINT_PATH")) and Path(path).is_file()
        ),
    )
    for name, label, readiness in (
        ("muscriptor", "MuScriptor", _has_muscriptor),
        ("yourmt3", "YourMT3+", _has_yourmt3),
        ("auto", "Automatic", lambda: _has_muscriptor() or _has_yourmt3()),
        ("off", "Off", lambda: True),
    ):
        registry.register_corroborator(
            name,
            _factory("pitch_backends", "GuitarCorroborator", name),
            description=label,
            readiness=readiness,
        )
    registry.register_fret_decoder(
        "audiofret_viterbi",
        _factory("refinement", "ViterbiFretDecoder", "audiofret_viterbi"),
        description="AudioFret + Viterbi",
        readiness=lambda: _has("tart_audiofret"),
    )
    registry.register_fret_decoder(
        "viterbi_only",
        _factory("refinement", "ViterbiFretDecoder", "viterbi_only"),
        description="Viterbi without learned fret priors",
        readiness=lambda: True,
    )
    registry.register_technique_classifier(
        "neural_mlp",
        _factory("refinement", "GuitarTechniqueClassifier", "neural_mlp"),
        description="Acoustic rules and neural technique head",
        readiness=lambda: _has("technique_head"),
    )
    registry.register_technique_classifier(
        "dsp_rules",
        _factory("refinement", "GuitarTechniqueClassifier", "dsp_rules"),
        description="Acoustic rules",
        readiness=lambda: True,
    )
    for name, symbol, label in (
        ("feedpak", "FeedPakExporter", "FeedPak"),
        ("musicxml", "MusicXmlExporter", "MusicXML"),
        ("gp5", "GuitarProExporter", "Guitar Pro 5"),
    ):
        registry.register_exporter(
            name,
            _factory("exporters", symbol),
            description=label,
            readiness=(lambda: find_spec("guitarpro") is not None)
            if name == "gp5"
            else lambda: True,
        )
