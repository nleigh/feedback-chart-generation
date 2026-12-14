"""Explicit experimental head capture with unchanged fret-serving semantics."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn

from src.ml.crnn_transcriber import (
    GuitarTabCRNN,
    N_BINS_CQT,
    _compute_rnn_input_dim,
    transcribe_guitar_logits_chunked,
)
from src.models.checkpoint_state import load_checkpoint_state

ATTACK_INFERENCE_VERSION = "declared-heads-linear-probability-v1"


def load_declared_head_model(
    checkpoint_path: Path,
    *,
    attack_enabled: bool,
    release_enabled: bool = False,
) -> GuitarTabCRNN:
    """Load a strict note-start checkpoint on CPU with explicitly requested heads.

    Moving the returned model to a GPU requires the caller's exclusive resource
    reservation and memory admission. This function does not qualify an artifact.
    """
    if not isinstance(attack_enabled, bool) or not isinstance(release_enabled, bool):
        raise ValueError("Requested head flags must be boolean")
    model = GuitarTabCRNN(
        _compute_rnn_input_dim(N_BINS_CQT),
        attack_head_enabled=attack_enabled,
        release_head_enabled=release_enabled,
    )
    load_checkpoint_state(
        model,
        checkpoint_path,
        expected_auxiliary_role="note_start",
        expected_attack_head=attack_enabled,
        expected_release_head=release_enabled,
    )
    return model.eval()


def infer_declared_heads(
    features: np.ndarray,
    model: nn.Module,
    chunk_size: int = 200,
    overlap: int = 20,
) -> dict[str, np.ndarray]:
    """Capture frets/onsets and every declared optional head once per window.

    Features are (168, frames). Return frets/attacks as (frames, 6, 20) and
    onsets/releases as (frames, 6); omit only explicitly disabled heads. Preserve
    the existing fret implementation and its exact linear probability weights.
    Checkpoint admission must establish the meaning of the onset head separately.
    """
    if (
        not isinstance(features, np.ndarray)
        or features.ndim != 2
        or features.shape[0] != 168
        or features.shape[1] <= 0
        or not np.issubdtype(features.dtype, np.floating)
        or not np.isfinite(features).all()
        or isinstance(chunk_size, bool)
        or not isinstance(chunk_size, int)
        or isinstance(overlap, bool)
        or not isinstance(overlap, int)
        or not 0 <= overlap < chunk_size
    ):
        raise ValueError("Invalid full-recording features or inference windows")
    release = getattr(model, "release_head_enabled", None)
    attack = getattr(model, "attack_head_enabled", None)
    if (
        not isinstance(release, bool)
        or not isinstance(attack, bool)
        or any(module.training for module in model.modules())
    ):
        raise ValueError("Require an evaluated model with explicit boolean head flags")
    shapes = {"onsets": (6,), "frets": (6, 22)}
    if release:
        shapes["releases"] = (6,)
    if attack:
        shapes["attacks"] = (6, 20)
    captured: dict[str, list[np.ndarray]] = {
        key: [] for key in shapes if key != "frets"
    }

    class ServingPair(nn.Module):
        """Return the serving pair while retaining all declared extra outputs."""

        def __init__(self) -> None:
            super().__init__()
            self.source = model

        def forward(self, value: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            outputs = self.source(value)
            if not isinstance(outputs, (tuple, list)) or len(outputs) != len(shapes):
                raise ValueError("Model outputs do not match declared head count")
            for (name, shape), output in zip(shapes.items(), outputs):
                if (
                    not isinstance(output, torch.Tensor)
                    or output.shape != (1, value.shape[-1], *shape)
                    or output.dtype != torch.float32
                    or not torch.isfinite(output).all()
                ):
                    raise ValueError(f"Invalid float32 shape or values for {name}")
                if name in captured:
                    captured[name].append(
                        torch.sigmoid(output).squeeze(0).detach().cpu().numpy()
                    )
            return outputs[0], outputs[1]

    frets = transcribe_guitar_logits_chunked(
        features, ServingPair(), chunk_size, overlap
    )
    total = features.shape[1]
    starts = [0] if total <= chunk_size else list(range(0, total, chunk_size - overlap))
    result = {"frets": frets}
    for name, chunks in captured.items():
        if len(chunks) != len(starts):
            raise ValueError("Captured windows differ from fret inference")
        shape = shapes[name]
        accum = np.zeros((total, *shape), dtype=np.float32)
        weights = np.zeros((total, *(1 for _ in shape)), dtype=np.float32)
        for start, chunk in zip(starts, chunks):
            end = min(start + chunk_size, total)
            length = end - start
            weight = np.ones((length, *(1 for _ in shape)), dtype=np.float32)
            if start > 0 and overlap:
                count = min(overlap, length)
                weight[:count] = np.linspace(0.0, 1.0, count).reshape(
                    count, *(1 for _ in shape)
                )
            if end < total and overlap:
                count = min(overlap, length)
                weight[-count:] = np.linspace(1.0, 0.0, count).reshape(
                    count, *(1 for _ in shape)
                )
            accum[start:end] += chunk * weight
            weights[start:end] += weight
        if np.any(weights <= 0):
            raise ValueError("Uncovered captured frames")
        result[name] = accum / weights
    return result


def infer_both_heads(
    features: np.ndarray, model: nn.Module, chunk_size: int, overlap: int
) -> tuple[np.ndarray, np.ndarray]:
    """Capture occupancy probabilities during unchanged serving fret inference."""
    if not 0 <= overlap < chunk_size or features.ndim != 2 or not features.shape[1]:
        raise ValueError("Invalid serving windows or features")
    chunks: list[np.ndarray] = []

    def capture(
        _module: nn.Module, _inputs: object, outputs: tuple[torch.Tensor, ...]
    ) -> None:
        chunks.append(torch.sigmoid(outputs[0]).squeeze(0).detach().cpu().numpy())

    handle = model.register_forward_hook(capture)
    try:
        frets = transcribe_guitar_logits_chunked(features, model, chunk_size, overlap)
    finally:
        handle.remove()
    total = features.shape[1]
    starts = [0] if total <= chunk_size else list(range(0, total, chunk_size - overlap))
    if len(starts) != len(chunks):
        raise ValueError("Auxiliary windows differ from serving inference")
    accum = np.zeros((total, 6), dtype=np.float32)
    weights = np.zeros((total, 1), dtype=np.float32)
    for start, chunk in zip(starts, chunks):
        end = min(start + chunk_size, total)
        length = end - start
        if chunk.shape != (length, 6) or not np.isfinite(chunk).all():
            raise ValueError("Invalid auxiliary probabilities")
        weight = np.ones((length, 1), dtype=np.float32)
        if start > 0 and overlap:
            count = min(overlap, length)
            weight[:count, 0] = np.linspace(0.0, 1.0, count)
        if end < total and overlap:
            count = min(overlap, length)
            weight[-count:, 0] = np.linspace(1.0, 0.0, count)
        accum[start:end] += chunk * weight
        weights[start:end] += weight
    if np.any(weights <= 0):
        raise ValueError("Uncovered occupancy frames")
    return frets, accum / weights
