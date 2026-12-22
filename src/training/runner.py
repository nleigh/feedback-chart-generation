"""Shared training policy, filesystem receipts, and device ownership."""

from __future__ import annotations

import json
import os
import random
import tempfile
from pathlib import Path
from typing import Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.utils.gpu_lock import CrossProcessGPULock

Target = Literal[
    "stage1",
    "audiofret",
    "muscriptor-lora",
    "technique-head",
    "role-classifier",
    "crnn",
]
VramTier = Literal["auto", "8gb", "16gb", "24gb+"]


class TrainingConfig(BaseModel):
    """Validated model policy and unified training parameters."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    target: Target
    architecture: str
    precision: Literal["fp32", "fp32_tf32", "bf16"]
    batch_size: int = Field(default=1, ge=1)
    grad_accum: int = Field(default=1, ge=1)
    epochs: int = Field(default=1, ge=1)
    samples_per_epoch: int | None = Field(default=None, ge=1)
    lr: float = Field(default=2e-5, gt=0)
    lr_cnn: float = Field(default=1.5e-4, gt=0)
    seed: int = 42
    gradient_checkpointing: bool = False
    chunk_microbatch: int | None = None
    ema_decay: float = Field(default=0.995, ge=0, lt=1)
    wise_alpha: float = Field(default=0.70, ge=0, lt=1)
    playability_aux_weight: float = Field(default=0.15, ge=0)
    role_mode: Literal["dual", "lead_only"] = "dual"
    tone_conditioning: bool = False
    tone_dim: int = Field(default=128, ge=32, le=1024)
    parameter_count_estimate: int | None = Field(default=None, ge=1)

    @model_validator(mode="after")
    def enforce_precision(self) -> Self:
        """Enforce the Kong and hFT specialist training policies."""
        if self.samples_per_epoch is not None and self.target not in {
            "stage1",
            "muscriptor-lora",
        }:
            raise ValueError(
                "samples_per_epoch is supported for Stage-1 and MuScriptor"
            )
        if self.target == "stage1" and self.architecture not in {
            "kong_crnn",
            "hft_transformer",
        }:
            raise ValueError("Unknown Stage-1 architecture")
        if self.architecture == "kong_crnn" and self.precision != "fp32_tf32":
            raise ValueError("Kong BiGRUs require FP32+TF32. bf16 AMP is unsupported.")
        if self.architecture == "hft_transformer" and (
            self.precision != "bf16"
            or not self.gradient_checkpointing
            or self.chunk_microbatch != 4
            or self.lr > 2.5e-5
        ):
            raise ValueError(
                "hFT requires bf16, gradient checkpointing, chunk_microbatch=4 and lr <= 2.5e-5"
            )
        if self.tone_conditioning and self.architecture != "hft_transformer":
            raise ValueError(
                "SimCLR tone_conditioning is only supported for hft_transformer"
            )
        return self

    def schedule(self, tier: VramTier) -> tuple[int, int]:
        """Fit microbatches to a VRAM tier while preserving effective batch size."""
        ceiling = {"8gb": 1, "16gb": 2, "24gb+": self.batch_size}
        if tier == "auto":
            from src.utils.device import recommended_inference_profile

            setting = recommended_inference_profile()["tier"]
            tier = (
                "24gb+"
                if setting == "high"
                else "16gb"
                if setting == "medium"
                else "8gb"
            )
        batch = min(self.batch_size, ceiling[tier])
        while self.batch_size % batch:
            batch -= 1
        return batch, self.batch_size // batch * self.grad_accum


_CHECKPOINT_PAIRS = {
    "stage1": ("last_stage1_state.pth", "best_stage1.pth"),
    "audiofret": ("last_audiofret_state.pt", "best_audiofret.pt"),
    "muscriptor-lora": ("last_lora_state.pt", "best_lora_adapter.pt"),
}


def training_checkpoints(
    target: str, out_dir: Path, *, resume: bool
) -> tuple[Path, Path]:
    """Return state and best paths, requiring both before resuming training."""
    if target not in _CHECKPOINT_PAIRS:
        raise ValueError(f"{target} does not support --resume")
    state, best = _CHECKPOINT_PAIRS[target]
    paths = out_dir / state, out_dir / best
    if resume:
        missing = [p.name for p in paths if not p.is_file() or p.stat().st_size == 0]
        if missing:
            raise ValueError(
                f"Cannot resume {target} in {out_dir}. Missing or empty checkpoints: {', '.join(missing)}"
            )
    return paths


def seed_training(seed: int, *, tf32: bool = False, cudnn_tf32: bool = False) -> None:
    """Seed all RNGs and opt into the trainer's CUDA TF32 policy."""
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        if tf32:
            torch.backends.cuda.matmul.allow_tf32 = True
        if cudnn_tf32:
            torch.backends.cudnn.allow_tf32 = True


def write_json_atomic(path: Path, payload: Any) -> None:
    """Publish JSON through a unique temporary sibling."""
    _publish(
        path,
        lambda target: target.write_text(
            json.dumps(payload, indent=2), encoding="utf-8"
        ),
    )


def save_checkpoint_atomic(payload: Any, path: Path) -> None:
    """Publish a checkpoint through a unique temporary sibling."""
    import torch

    _publish(path, lambda target: torch.save(payload, str(target)))


def _publish(path: Path, writer: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, filename = tempfile.mkstemp(
        dir=path.parent, prefix=path.name + ".", suffix=".tmp"
    )
    os.close(fd)
    temporary = Path(filename)
    try:
        writer(temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


class ManagedTrainingSession:
    """Own a GPU training lock and optionally emit a receipt for the run."""

    def __init__(
        self,
        name: str,
        *,
        force: bool = False,
        receipt: Path | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.lock = CrossProcessGPULock(name, force=force)
        self.receipt = receipt
        self.metadata = metadata or {}

    def acquire(self) -> None:
        """Acquire the shared accelerator reservation."""
        self.lock.acquire()

    def release(self) -> None:
        """Release the shared accelerator reservation."""
        self.lock.release()

    def __enter__(self) -> Self:
        self.acquire()
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        try:
            if self.receipt is not None:
                write_json_atomic(
                    self.receipt,
                    {**self.metadata, "status": "failed" if exc else "completed"},
                )
        finally:
            self.release()
