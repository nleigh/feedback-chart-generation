"""Safe-by-default PyTorch checkpoint loader (`weights_only=True` first)."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

import torch

logger = logging.getLogger(__name__)


def safe_torch_load(
    checkpoint_path: str | Path,
    *,
    map_location: Any = "cpu",
    allow_unsafe_env: str = "FEEDBACK_ALLOW_UNSAFE_CHECKPOINT_LOAD",
) -> Any:
    """Load a PyTorch checkpoint using `weights_only=True` first.

    Falls back to `weights_only=False` only when `allow_unsafe_env` is explicitly
    set to a truthy value (`1`, `true`, `yes`), preventing arbitrary pickle code
    execution from untrusted checkpoint files by default.
    """
    path_str = str(checkpoint_path)
    try:
        return torch.load(path_str, map_location=map_location, weights_only=True)
    except Exception as exc:
        allow_unsafe = os.environ.get(allow_unsafe_env, "").strip().lower() in {
            "1",
            "true",
            "yes",
        }
        if not allow_unsafe:
            raise RuntimeError(
                f"Refusing unsafe pickle deserialization for {path_str}. "
                f"Verify the checkpoint SHA-256 and set {allow_unsafe_env}=1 only "
                f"for trusted legacy checkpoints. Original error: {exc}"
            ) from exc
        logger.warning(
            "Loading %s with weights_only=False because %s=1 is set.",
            path_str,
            allow_unsafe_env,
        )
        return torch.load(path_str, map_location=map_location, weights_only=False)
