"""Experimental three-head inference with the existing serving fret path."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from src.ml.crnn_transcriber import transcribe_guitar_logits_chunked

RELEASE_INFERENCE_VERSION = "three-head-linear-probability-v1"


def infer_release_heads(
    features: np.ndarray, model: nn.Module, chunk_size: int = 200, overlap: int = 20
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return aligned fret, note-start and release probabilities for a recording.

    Require an evaluated, explicitly enabled release model. Run each window once,
    retaining the existing fret implementation and applying its exact linear
    probability weights to the two event heads. Features are (168, frames).
    """
    if (
        features.ndim != 2
        or features.shape[0] != 168
        or features.shape[1] <= 0
        or not np.isfinite(features).all()
        or isinstance(chunk_size, bool)
        or not isinstance(chunk_size, int)
        or isinstance(overlap, bool)
        or not isinstance(overlap, int)
        or not 0 <= overlap < chunk_size
    ):
        raise ValueError("Invalid full-recording features or inference windows")
    if getattr(model, "release_head_enabled", False) is not True or model.training:
        raise ValueError("Require an evaluated model with explicit release support")
    chunks: list[np.ndarray] = []

    class ServingPair(nn.Module):
        """Expose two serving outputs while retaining both event heads."""

        def __init__(self) -> None:
            super().__init__()
            self.source = model

        def forward(self, value: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            outputs = self.source(value)
            if not isinstance(outputs, (tuple, list)) or len(outputs) != 3:
                raise ValueError("Release model must return exactly three heads")
            expected = (1, value.shape[-1], 6)
            if outputs[0].shape != expected or outputs[2].shape != expected:
                raise ValueError("Event heads must align to the input frames")
            if outputs[1].shape != (*expected, 22) or any(
                not torch.isfinite(x).all() for x in outputs
            ):
                raise ValueError("Invalid release-model output shape or values")
            chunks.append(
                torch.stack(
                    (torch.sigmoid(outputs[0]), torch.sigmoid(outputs[2])), dim=-1
                )
                .squeeze(0)
                .detach()
                .cpu()
                .numpy()
            )
            return outputs[0], outputs[1]

    frets = transcribe_guitar_logits_chunked(
        features, ServingPair(), chunk_size, overlap
    )
    total = features.shape[1]
    starts = [0] if total <= chunk_size else list(range(0, total, chunk_size - overlap))
    if len(chunks) != len(starts):
        raise ValueError("Event windows differ from fret inference")
    accum = np.zeros((total, 6, 2), dtype=np.float32)
    weights = np.zeros((total, 1, 1), dtype=np.float32)
    for start, chunk in zip(starts, chunks):
        end = min(start + chunk_size, total)
        length = end - start
        weight = np.ones((length, 1, 1), dtype=np.float32)
        if start > 0 and overlap:
            count = min(overlap, length)
            weight[:count, 0, 0] = np.linspace(0.0, 1.0, count)
        if end < total and overlap:
            count = min(overlap, length)
            weight[-count:, 0, 0] = np.linspace(1.0, 0.0, count)
        accum[start:end] += chunk * weight
        weights[start:end] += weight
    if np.any(weights <= 0):
        raise ValueError("Uncovered event frames")
    events = accum / weights
    return frets, events[:, :, 0], events[:, :, 1]
