"""Environment, dependency, and specialist checkpoint readiness diagnostics."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import platform
import shutil
import sys
from typing import Any

from src.config import PROJECT_ROOT, resolve_models_dir
from src.pipeline.chart_options import BUILTIN_PRESETS
from src.utils.model_bootstrap import MODEL_SPECS
from src.utils.separator_check import separator_problems


_MODEL_IDS = {
    "bs_roformer": ("bs_roformer_sw",),
    "tart": ("tart_stage1", "tart_audiofret"),
    "kong_stage1": ("tart_stage1",),
    "muscriptor_lora": ("muscriptor_lora_v3_1200", "tart_audiofret"),
    "muscriptor": ("muscriptor_lora_v3_1200",),
    "yourmt3": ("yourmt3",),
    "audiofret_viterbi": ("tart_audiofret",),
    "neural_mlp": ("technique_head",),
}
_COMPONENT_MODULES = {
    "bs_roformer": "audio_separator",
    "htdemucs_6s": "demucs",
    "yourmt3": "mt3_infer",
    "gp5": "guitarpro",
}


def inspect_project(
    *,
    project_root: Path = PROJECT_ROOT,
) -> dict[str, Any]:
    """Return actionable environment diagnostics without mutating machine state."""
    modules = ["torch", "torchaudio", "fastapi", "pydantic", "librosa", "demucs"]
    tools = ["git", "node", "docker", "ffmpeg", "ffprobe"]
    tool_paths = {tool: bool(shutil.which(tool)) for tool in tools}

    ckpt_dir = (project_root / "checkpoints").resolve()
    candidate_models = resolve_models_dir()
    models_dir = candidate_models if candidate_models.is_dir() else None
    specialist_models: dict[str, bool] = {}
    if models_dir is not None:
        specialist_models = {
            "bs_roformer_sw": (
                models_dir / "guitar-separation" / "bs-roformer" / "BS-Roformer-SW.ckpt"
            ).is_file(),
            "tart_stage1": (
                models_dir / "tart-finetuned" / "stage1" / "best_stage1_wise.pth"
            ).is_file(),
            "tart_audiofret": any(
                (models_dir / "tart-finetuned" / "audiofret" / name).is_file()
                for name in (
                    "audiofret_wise70.pt",
                    "best_audiofret_wise.pt",
                    "audiofret_active.pt",
                )
            ),
            "muscriptor_lora_v3_1200": (
                models_dir / "muscriptor-finetuned" / "v3_1200" / "model.safetensors"
            ).is_file(),
            "hft_maestro_v3": (
                models_dir / "hft-transformer" / "hft_maestro_v3_state_dict.pt"
            ).is_file(),
        }
    return {
        "python": platform.python_version(),
        "python_supported": sys.version_info[:2] == (3, 11),
        "modules": {
            module: importlib.util.find_spec(module) is not None for module in modules
        },
        "tools": tool_paths,
        "checkpoint": {
            "configured": ckpt_dir.is_dir() and any(ckpt_dir.glob("*.ckpt")),
        },
        "ai_models": {
            "separator_problems": separator_problems(candidate_models),
            "configured": any(specialist_models.values()),
            "directory_exists": models_dir is not None,
            "specialist_checkpoints": specialist_models,
        },
    }


def inspect_preset(
    name: str,
    config_path: Path | None,
    stage1: Path | None,
    *,
    stage1_sha256: str | None = None,
    require_cuda: bool = False,
) -> dict[str, Any]:
    """Report local charting prerequisites for a resolved preset."""
    from src.pipeline.builtin_plugins import tart_runtime_available
    from src.pipeline.preset_loader import load_preset
    from src.pipeline.registry import default_registry

    preset = load_preset(name, config_path)
    config = preset.pipeline_config()
    pitch_backend = config.pitch_transcriber or "tart"
    if stage1 is not None and pitch_backend not in {"tart", "kong_stage1"}:
        raise ValueError("--stage1-ckpt requires a Kong or TART pitch detector")
    if stage1_sha256 and stage1 is None:
        raise ValueError("--stage1-sha256 requires --stage1-ckpt")

    missing = [
        f"Install the ML environment to provide {module}"
        for module in ("torch", "librosa", "pretty_midi")
        if importlib.util.find_spec(module) is None
    ]
    missing.extend(
        f"Add {tool} to PATH"
        for tool in ("ffmpeg", "ffprobe")
        if not shutil.which(tool)
    )
    cuda_available = False
    if importlib.util.find_spec("torch") is not None:
        try:
            import torch

            cuda_available = bool(torch.cuda.is_available())
        except (ImportError, OSError, RuntimeError):
            missing.append("Repair the PyTorch installation")
    if require_cuda and not cuda_available:
        missing.append("CUDA is unavailable. Check the NVIDIA driver and PyTorch build")

    installed = default_registry().describe_capabilities()
    available = {
        entry["id"]: entry["available"]
        for entries in installed.values()
        for entry in entries
    }
    root = resolve_models_dir()
    paths = {spec.id: root / spec.rel_path for spec in MODEL_SPECS}
    if not config.separator or config.separator == "auto":
        separator = "bs_roformer" if available["bs_roformer"] else "htdemucs_6s"
    else:
        separator = config.separator
    if separator in {"bs_roformer", "stem_fission"}:
        missing.extend(separator_problems(root))
    if separator == "stem_fission":
        from src.audio.stem_fission_runner import preflight_problems

        missing.extend(preflight_problems())
    components = (
        config.ingestor,
        separator,
        *(("bs_roformer",) if separator == "stem_fission" else ()),
        pitch_backend,
        config.corroborator or "auto",
        config.fret_decoder,
        config.technique_classifier,
        *config.exporters,
    )
    required_models = {
        model_id for backend in components for model_id in _MODEL_IDS.get(backend, ())
    }
    if stage1 is not None:
        required_models.discard("tart_stage1")
    for model_id in sorted(required_models):
        path = paths[model_id]
        if not path.is_file() or path.stat().st_size == 0:
            missing.append(f"Checkpoint {model_id} is missing or empty")

    for backend in components:
        from src.config import get_env

        if backend == "bs_roformer" and get_env("SEPARATOR_PYTHON"):
            continue
        module = _COMPONENT_MODULES.get(backend)
        if module and importlib.util.find_spec(module) is None:
            missing.append(f"Install {module} for {backend}")
    if pitch_backend in {"tart", "muscriptor_lora"} and not tart_runtime_available():
        missing.append(
            "Install transformers for native TART or configure the legacy runtime"
        )
    if {"muscriptor", "muscriptor_lora"}.intersection(components) and not (
        shutil.which("uvx") or shutil.which("muscriptor")
    ):
        missing.append("Add uvx or the MuScriptor CLI to PATH")
    if pitch_backend == "guitar_tab_crnn" and not available[pitch_backend]:
        missing.append(
            "Configure the qualified legacy checkpoint with CRNN_CHECKPOINT_PATH"
        )

    verified = None
    if stage1 is not None:
        if not stage1.is_file() or stage1.stat().st_size == 0:
            missing.append("Stage-1 checkpoint is missing or empty")
        elif stage1_sha256:
            with stage1.open("rb") as checkpoint:
                verified = (
                    hashlib.file_digest(checkpoint, "sha256").hexdigest()
                    == stage1_sha256.lower()
                )
            if not verified:
                missing.append("Stage-1 checkpoint SHA-256 mismatch")

    return {
        "preset": name,
        "components": components,
        "cuda_available": cuda_available,
        "stage1_sha256_verified": verified,
        "missing": missing,
        "ready": not missing,
    }


def main(argv: list[str] | None = None) -> None:
    """Print inventory or fail when a selected preset cannot be provisioned."""
    parser = argparse.ArgumentParser(
        prog="feedback-chart-generation doctor", description=__doc__
    )
    parser.add_argument("--preset", choices=BUILTIN_PRESETS)
    parser.add_argument("--pipeline-config", type=Path)
    parser.add_argument("--stage1-ckpt", type=Path)
    parser.add_argument("--stage1-sha256")
    parser.add_argument("--require-cuda", action="store_true")
    args = parser.parse_args(argv)
    report = inspect_project()
    if any(vars(args).values()):
        try:
            preflight = inspect_preset(
                args.preset or "default",
                args.pipeline_config,
                args.stage1_ckpt,
                stage1_sha256=args.stage1_sha256,
                require_cuda=args.require_cuda,
            )
        except (OSError, ValueError):
            parser.error(
                "Unable to inspect preset. Check the configuration, override and permissions."
            )
        report["preflight"] = preflight
    print(json.dumps(report, indent=2))
    if "preflight" in report and not report["preflight"]["ready"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
