"""Verify bounded Stage-1 scoring and independent seam accounting."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any
import weakref

import numpy as np
import pytest
import torch

from src.training.trainers import stage1


def _decode(
    rolls: dict[str, np.ndarray], onset: float, *args: Any
) -> list[dict[str, Any]]:
    scores = rolls["scores"]
    return [
        dict(onset_time=0.2, midi_note=pitch)
        for pitch, value in enumerate(scores)
        if value >= onset
    ]


def test_scores_stream_and_retain_only_requested_predictions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(stage1, "_decode_val_events", _decode)
    arrays: list[weakref.ReferenceType[np.ndarray]] = []

    def predict(*args: Any, **kwargs: Any) -> dict[str, np.ndarray]:
        assert sum(ref() is not None for ref in arrays) <= 2
        scores = np.array([0.25, 0.75], dtype=np.float32)
        arrays.append(weakref.ref(scores))
        return {"scores": scores}

    monkeypatch.setattr(stage1, "predict_song_probs", predict)
    notes = [dict(start=0.2, pitch=1)]
    songs = [dict(lead_notes=notes, waveform=np.ones(1)) for _ in range(25)]
    metrics, cached = stage1.evaluate_stage1_on_songs(
        torch.nn.Identity(), songs, "cpu", decode_workers=1, keep_probs=False
    )
    assert cached == [] and len(arrays) == 25
    assert metrics == dict(
        mean_f1=0.6667, mean_p=0.5, mean_r=1, micro_f1=0.6667, n_songs=25
    )
    assert all(ref() is None for ref in arrays)
    _, kept = stage1.evaluate_stage1_on_songs(torch.nn.Identity(), songs[:2], "cpu")
    assert len(kept) == 2 and kept[0]["scores"].dtype == np.float32
    with pytest.raises(ValueError, match="zip"):
        stage1.evaluate_stage1_on_songs(
            torch.nn.Identity(), songs[:1], "cpu", cached_probs=kept
        )


def test_grid_streams_once_and_preserves_tie_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(stage1, "_decode_val_events", _decode)
    arrays: list[weakref.ReferenceType[np.ndarray]] = []

    def predictions() -> Iterator[dict[str, np.ndarray]]:
        for _ in range(12):
            assert sum(ref() is not None for ref in arrays) <= 2
            scores = np.array([0.25, 0.75], dtype=np.float32)
            arrays.append(weakref.ref(scores))
            yield {"scores": scores}

    thresholds, metrics = stage1.calibrate_stage1_thresholds_parallel(
        predictions(),
        [[dict(start=0.2, pitch=1)]] * 12,
        onset_grid=(0.1, 0.5, 0.6),
        frame_grid=(0.2, 0.3),
        max_workers=1,
    )
    assert len(arrays) == 12 and all(ref() is None for ref in arrays)
    assert thresholds == dict(
        onset_threshold=0.5, frame_threshold=0.2, offset_threshold=0.3
    )
    assert metrics == dict(mean_f1=1, mean_p=1, mean_r=1, micro_f1=1, n_songs=12)
    with pytest.raises(ValueError, match="zip"):
        stage1.calibrate_stage1_thresholds_parallel([], [[]], max_workers=1)


@pytest.mark.parametrize("samples", [160000, 160001, 320000, 320001, 480000])
def test_streaming_inference_keeps_exact_last_frame(samples: int) -> None:
    """Identify each retained frame by the source time seen by the model."""

    class FrameClock(torch.nn.Module):
        def forward(self, wave: torch.Tensor) -> dict[str, torch.Tensor]:
            frames = (
                (wave[:, 0, None] + torch.arange(1001)).unsqueeze(-1).expand(-1, -1, 88)
            )
            return dict(
                reg_onset_output=frames,
                reg_offset_output=frames,
                frame_output=frames,
                velocity_output=frames,
            )

    audio = np.arange(samples, dtype=np.float32) / 160
    result = stage1.predict_song_probs(FrameClock(), audio, "cpu", batch_size=2)
    for roll in result.values():
        np.testing.assert_array_equal(roll[:, 0], np.arange(round(samples / 160) + 1))
