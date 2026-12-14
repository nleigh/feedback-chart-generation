from __future__ import annotations

import datetime
import hashlib
from pathlib import Path
import platform
import subprocess
from typing import Any

from pydantic import BaseModel, ConfigDict, Field
import torch


def get_git_commit() -> str:
    """Retrieve current git commit hash."""
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        return res.stdout.strip()
    except Exception:
        return "unknown"


def get_hardware_info() -> dict[str, Any]:
    """Inspect local hardware and execution environment."""
    info: dict[str, Any] = {
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
    }
    if torch.cuda.is_available() and torch.cuda.device_count() > 0:
        try:
            info["gpu_name"] = torch.cuda.get_device_name(0)
            info["gpu_count"] = torch.cuda.device_count()
            info["cuda_version"] = torch.version.cuda
        except Exception:
            pass
    return info


class EpochMetrics(BaseModel):
    """Metrics recorded for a single training and validation epoch."""

    model_config = ConfigDict(extra="forbid")

    epoch: int = Field(..., ge=0)
    train_loss: float = Field(...)
    val_loss: float | None = Field(default=None)
    val_f1_frets: float | None = Field(default=None)
    val_f1_onset: float | None = Field(default=None)
    val_f1_string_occupancy: float | None = Field(default=None)
    val_f1_note_release_1frame: float | None = Field(default=None)
    val_f1_note_attack_1frame: float | None = Field(default=None)
    epoch_duration_sec: float | None = Field(default=None)
    peak_vram_mb: float | None = Field(default=None)


class RunManifest(BaseModel):
    """Reproducible training run manifest recording all provenance metadata."""

    model_config = ConfigDict(extra="forbid")

    run_id: str = Field(..., description="Unique run identifier.")
    timestamp: str = Field(
        default_factory=lambda: datetime.datetime.now(datetime.timezone.utc).isoformat()
    )
    git_commit: str = Field(default_factory=get_git_commit)
    environment: dict[str, Any] = Field(default_factory=get_hardware_info)
    dataset_path: str = Field(...)
    dataset_sha256: str = Field(...)
    splits: dict[str, list[str]] = Field(...)
    split_hashes: dict[str, str] = Field(...)
    seed: int = Field(default=42)
    hyperparameters: dict[str, Any] = Field(default_factory=dict)
    epoch_history: list[EpochMetrics] = Field(default_factory=list)
    best_checkpoint_path: str | None = Field(default=None)
    best_checkpoint_sha256: str | None = Field(default=None)
    best_val_f1_frets: float | None = Field(default=None)
    best_val_f1_onset: float | None = Field(default=None)

    def save_json(self, output_path: str | Path) -> None:
        """Save the manifest to a JSON file."""
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with open(out_p, "w", encoding="utf-8") as f:
            f.write(self.model_dump_json(indent=2))


def compute_checkpoint_sha256(path: str | Path) -> str:
    """Compute SHA256 of a saved model checkpoint file."""
    hasher = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()
