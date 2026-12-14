"""Probe the filesystem operations required for durable pipeline output."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import tempfile


from src.config import resolve_models_dir as _resolve_configured_models_dir
from src.config import resolve_tart_trial
from src.utils.separator_check import separator_problems


def resolve_models_dir() -> Path:
    """Resolve the local or containerized AI models directory."""
    return _resolve_configured_models_dir()


def specialist_resources_ready() -> bool:
    """Check local specialist assets without claiming model qualification."""
    trial = resolve_tart_trial()
    models = resolve_models_dir()
    tart_python = (
        trial / "env/Scripts/python.exe"
        if os.name == "nt"
        else trial / "env/bin/python"
    )
    legacy_available = (
        tart_python.is_file() and (trial / "upstream/predict.py").is_file()
    )
    backend = (
        os.environ.get("FEEDBACK_TART_BACKEND")
        or os.environ.get("RS_TART_BACKEND")
        or "auto"
    ).strip().lower() or "auto"
    if backend == "legacy" or (backend == "auto" and legacy_available):
        tart_ready = legacy_available
    elif backend in {"auto", "native"}:
        tart_ready = (
            importlib.util.find_spec("src.ml.audiofret_vocabulary") is not None
            and importlib.util.find_spec("transformers") is not None
        )
    else:
        tart_ready = False
    required = [
        models / "tart-finetuned/stage1/best_stage1_wise.pth",
        models / "tart-finetuned/audiofret/audiofret_wise70.pt",
        models / "muscriptor-finetuned/v3_1200/model.safetensors",
    ]
    return (
        tart_ready
        and all(path.is_file() for path in required)
        and not separator_problems(models)
    )


def storage_ready(root: Path) -> bool:
    """Check write, flush, rename and read in an isolated temporary directory.

    The configured root must already exist. Probe files are removed on exit;
    existing application files are never used as test targets.
    """
    try:
        with tempfile.TemporaryDirectory(prefix=".readiness-", dir=root) as temporary:
            source = Path(temporary) / "pending"
            destination = Path(temporary) / "committed"
            payload = b"pipeline-storage-probe-v1"
            with source.open("xb") as stream:
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(source, destination)
            if destination.read_bytes() != payload:
                return False
        return True
    except OSError:
        return False
