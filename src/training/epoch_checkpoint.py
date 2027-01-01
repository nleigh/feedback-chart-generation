"""Verify training inputs and commit best weights only after saving epoch state."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any

import torch

from src.training.corpus_schema import sha256, validate_source_groups
from src.training.random_state import TRAINING_RNG_KEYS
from src.training.runner import save_checkpoint_atomic


def fitting_identity(records: list[dict[str, Any]], stem_key: str) -> str:
    """Pin each label and stem to its ordered split without reading held-out data."""
    validate_source_groups(records)
    evidence = []
    for row in records:
        if row.get("split") not in {"train", "val"}:
            continue
        labels = sha256(Path(row["annotations"]))
        audio = sha256(Path(row[stem_key]))
        stem_digest = (
            "audio_sha256" if stem_key == "guitar_22k" else "guitar_16k_sha256"
        )
        if (
            row.get(stem_digest, audio) != audio
            or row.get("annotation_sha256", labels) != labels
        ):
            raise ValueError(f"Changed training input for {row['song_id']}")
        evidence.append((row["song_id"], row["split"], labels, audio))
    if {row[1] for row in evidence} != {"train", "val"}:
        raise ValueError("Training requires both train and val records")
    return hashlib.sha256(json.dumps(evidence).encode()).hexdigest()


@dataclass
class BestCheckpoint:
    """Keep the previous best available until the epoch state commits its replacement."""

    path: Path
    digest: str
    previous: str | None = None

    @property
    def pending(self) -> Path:
        """Return the sibling reserved for the next improvement."""
        return self.path.with_name(f".{self.path.name}.pending")

    def stage(self, payload: dict[str, Any]) -> None:
        """Write an improvement without invalidating the last resumable epoch."""
        self.verify()
        save_checkpoint_atomic(payload, self.pending)
        self.previous = self.digest
        self.digest = sha256(self.pending)

    def verify(self) -> None:
        """Reject a substituted or missing best before model selection."""
        if (
            self.path.is_symlink()
            or not self.path.is_file()
            or sha256(self.path) != self.digest
        ):
            raise ValueError("Best checkpoint differs from the saved epoch")

    def publish(self) -> None:
        """Finish a committed improvement only over its exact predecessor."""
        if self.previous is None:
            return
        if (
            self.path.is_symlink()
            or self.pending.is_symlink()
            or not self.pending.is_file()
            or sha256(self.pending) != self.digest
            or sha256(self.path) != self.previous
        ):
            raise ValueError("Changed pending or previous best checkpoint")
        self.pending.replace(self.path)
        self.previous = None


def load_resume_state(
    state: Path,
    best: Path,
    config: dict[str, Any],
) -> dict[str, Any]:
    """Recover the exact best weights committed by a compatible epoch."""
    saved = torch.load(state, map_location="cpu", weights_only=True)
    if saved.get("training_config") != config:
        raise ValueError("Resume training settings, split or inputs changed")
    if set(saved.get("rng_state", {})) != TRAINING_RNG_KEYS:
        raise ValueError("Resume requires complete RNG state")
    digest = saved.get("best_checkpoint_sha256")
    if not digest:
        raise ValueError("Missing best checkpoint digest in saved epoch")
    checkpoint = BestCheckpoint(best, digest, saved.get("previous_best_sha256"))
    if sha256(best) != digest:
        checkpoint.publish()
    checkpoint.verify()
    return saved
