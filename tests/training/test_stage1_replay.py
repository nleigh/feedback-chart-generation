"""Measure Stage-1 memory and verify epoch-boundary recovery."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
import soundfile as sf
import torch

from src.training.trainers import stage1
from src.training.corpus_schema import sha256 as file_sha256


def _corpus(root: Path) -> None:
    rows = []
    for i, name in enumerate(("north", "east", "westward")):
        song = root / name
        song.mkdir()
        labels = song / "annotations.json"
        labels.write_text(
            json.dumps(
                dict(
                    lead_notes=[
                        dict(start=0.1, duration=0.7, pitch=40, string=0, fret=0)
                    ],
                    rhythm_only_notes=[],
                )
            )
        )
        row: dict[str, Any] = dict(
            song_id=name,
            artist_key=name,
            split="val" if i == 2 else "train",
            annotations=str(labels),
            annotation_sha256=file_sha256(labels),
            guitar_16k=str(song / "16.wav"),
            guitar_22k=str(song / "22.wav"),
        )
        for rate, key, digest in (
            (16000, "guitar_16k", "guitar_16k_sha256"),
            (22050, "guitar_22k", "audio_sha256"),
        ):
            t = np.arange(rate) / rate - 0.1
            signal = np.where(
                t >= 0, np.sin(2 * np.pi * 82.41 * t) * np.exp(-(5 + i) * t), 0
            )
            sf.write(row[key], signal, rate)
            row[digest] = file_sha256(Path(row[key]))
        rows.append(row)
    (root / "corpus_manifest.json").write_text(json.dumps(rows))


def _compare(left: Any, right: Any) -> None:
    if isinstance(left, torch.Tensor):
        assert torch.equal(left, right)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            _compare(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        for a, b in zip(left, right, strict=True):
            _compare(a, b)
    else:
        assert left == right


def _fit_pair(root: Path, weights: Path) -> None:
    _corpus(root)
    pause = root / "pause"
    last = "last_stage1_state.pth"
    control, interrupted = root / "control", root / "interrupted"

    def fit(output: Path, resume: bool = False) -> dict[str, Any]:
        return stage1.train_stage1(
            root,
            weights,
            output,
            epochs=2,
            samples_per_epoch=2,
            batch_size=1,
            grad_accum=2,
            preload_audio=False,
            pause_file=pause,
            resume=resume,
            pitch_shift_semitones=2,
            pitch_shift_prob=1,
        )

    save = stage1._torch_save_atomic

    def request_pause(state: dict[str, Any], path: Path) -> None:
        save(state, path)
        if path.name == last:
            pause.touch()

    expected = fit(control)
    with patch.object(stage1, "_torch_save_atomic", request_pause):
        partial = fit(interrupted)
    assert partial["paused"] and partial["last_epoch"] == 1
    pause.unlink()
    best = interrupted / "best_stage1.pth"
    original = best.read_bytes()
    checkpoint = torch.load(best, map_location="cpu", weights_only=True)
    torch.save(dict(checkpoint, epoch=99), best)
    with pytest.raises(ValueError, match="Best checkpoint differs"):
        fit(interrupted, resume=True)
    best.write_bytes(original)
    del checkpoint, original
    resumed = fit(interrupted, resume=True)
    assert expected["history"] == resumed["history"]
    a, b = [
        torch.load(path / last, map_location="cpu", weights_only=True)
        for path in (control, interrupted)
    ]
    assert a["global_step"] == b["global_step"] == 2
    for key in ("model", "ema_model", "optimizer", "scheduler", "rng_state"):
        _compare(a[key], b[key])
    torch.save(dict(b, rng_state={}), interrupted / last)
    with (
        patch.object(stage1, "build_stage1_model") as build,
        pytest.raises(ValueError, match="complete RNG"),
    ):
        fit(interrupted, resume=True)
    build.assert_not_called()


def test_stage1_replay(tmp_path: Path) -> None:
    """Exercise the trainer with stochastic predictions and no external weights."""

    class Tiny(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.bias = torch.nn.Parameter(torch.zeros(1))

        def forward(self, wave: torch.Tensor) -> dict[str, torch.Tensor]:
            logits = self.bias + torch.rand(len(wave)) + wave.mean(dim=1)
            values = logits.sigmoid().view(-1, 1, 1).expand(-1, 1001, 88)
            return {
                name: values
                for name in (
                    "reg_onset_output",
                    "reg_offset_output",
                    "frame_output",
                    "velocity_output",
                )
            }

    weights = tmp_path / "base.pth"
    weights.write_bytes(b"fixture")
    metrics = dict(mean_f1=0.0, mean_p=0.0, mean_r=0.0, micro_f1=0.0, n_songs=1)
    with (
        patch.object(torch.cuda, "is_available", return_value=False),
        patch.object(
            stage1, "build_stage1_model", side_effect=lambda *a, **kw: (Tiny(), {})
        ),
        patch.object(stage1, "evaluate_stage1_on_songs", return_value=(metrics, [])),
        patch.object(
            stage1, "calibrate_stage1_thresholds_parallel", return_value=({}, metrics)
        ),
    ):
        _fit_pair(tmp_path, weights)
