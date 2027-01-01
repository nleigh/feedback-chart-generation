"""Exercise the MuScriptor trainer with a small CPU LoRA model."""

from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from safetensors.torch import load_file, save_file
import torch
from torch import nn

from src.training.trainers import muscriptor as trainer
from src.training.epoch_checkpoint import BestCheckpoint
from src.training.corpus_schema import sha256 as file_sha256
from tests.training.test_stage1_replay import _compare, _corpus


class _Conditions(nn.Identity):
    def tokenize(self, wave: torch.Tensor) -> torch.Tensor:
        return wave.abs().amax(dim=-1).reshape(-1, 1, 1)


class _Tiny(nn.Module):
    initial_token_id = 1394

    def __init__(self) -> None:
        super().__init__()
        self.condition_provider = _Conditions()
        self.embed = nn.Embedding(1400, 4)
        block = nn.Module()
        block.linear1 = nn.Linear(4, trainer.MUSCRIPTOR_ACTIVE_VOCAB_SIZE)
        self.layers = nn.ModuleList([block])

    def forward(
        self, ids: torch.Tensor, cond: torch.Tensor, **kwargs: Any
    ) -> torch.Tensor:
        return self.layers[0].linear1(self.embed(ids) + cond)


@pytest.mark.parametrize("change", ["missing", "extra", "broadcast", "nan", "dtype"])
def test_adapter_validation_before_copy(change: str) -> None:
    """Reject a damaged late tensor without touching any model weights."""
    model = _Tiny()
    trainer.inject_muscriptor_lora(model, r=2)
    original = trainer._extract_lora_state_dict(model)
    state = {key: value + 1 for key, value in original.items()}
    last = next(reversed(state))
    if change == "missing":
        state.pop(last)
    elif change == "extra":
        state["embed.weight"] = torch.zeros_like(model.embed.weight)
    elif change == "broadcast":
        state[last] = state[last][:1]
    elif change == "nan":
        state[last].fill_(float("nan"))
    else:
        state[last] = state[last].double()
    with pytest.raises(ValueError, match="adapter"):
        trainer._load_lora_state_dict(model, state)
    _compare(original, trainer._extract_lora_state_dict(model))


def test_muscriptor_replay(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Compare training, epoch selection and merged files across a pause."""
    _corpus(tmp_path)
    base = tmp_path / "base.safetensors"
    save_file(_Tiny().state_dict(), str(base))
    upstream = MagicMock()
    config = SimpleNamespace(dim=4, num_heads=1, num_layers=1, card=1400)
    upstream._CONFIGS = {"large": config}

    def load(*, weights_path: Path, **kwargs: Any) -> SimpleNamespace:
        model = _Tiny()
        model.load_state_dict(
            load_file(str(base if weights_path == "large" else weights_path))
        )
        return SimpleNamespace(_model=model)

    upstream.TranscriptionModel.load_model.side_effect = load
    monkeypatch.setitem(sys.modules, "muscriptor.transcription_model", upstream)
    monkeypatch.setitem(sys.modules, "muscriptor.models.lm", MagicMock())
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(trainer, "ensure_muscriptor_importable", MagicMock())
    monkeypatch.setattr(
        trainer, "enable_transformer_gradient_checkpointing", MagicMock()
    )
    monkeypatch.setattr(trainer, "_build_batch_conditions", lambda wav, *args: wav)
    _check_replay(tmp_path, base)


def _check_replay(tmp_path: Path, base: Path) -> None:
    pause = tmp_path / "pause"
    last = "last_lora_state.pt"
    control, split = tmp_path / "control", tmp_path / "split"
    save = trainer._torch_save_atomic

    def request_pause(state: dict[str, Any], path: Path) -> None:
        save(state, path)
        if path.name == last:
            pause.touch()

    def fit(output: Path, resume: bool = False) -> dict[str, Any]:
        scores = iter([0.3] if resume else [0.1, 0.2, 0.3])

        def decode(*args: Any, **kwargs: Any) -> dict[str, float]:
            return dict(mean_f1=next(scores, 0.4), mean_p=0.4, mean_r=0.4)

        with patch.object(trainer, "evaluate_val_decode_f1", decode):
            return trainer.train_muscriptor_lora(
                tmp_path,
                output,
                epochs=2,
                samples_per_epoch=2,
                batch_size=1,
                grad_accum=1,
                val_loss_chunks=1,
                lora_r=2,
                lora_dropout=0.35,
                pause_file=pause,
                resume=resume,
            )

    expected = fit(control)
    with (
        patch.object(trainer, "_torch_save_atomic", request_pause),
        patch.object(BestCheckpoint, "publish", side_effect=OSError("power loss")),
        pytest.raises(OSError, match="power loss"),
    ):
        fit(split)
    best = split / "best_lora_adapter.pt"
    pending = BestCheckpoint(best, file_sha256(best)).pending
    assert pending.is_file()
    partial = fit(split, True)
    assert partial["paused"] and partial["last_epoch"] == 1
    assert not pending.exists()
    pause.unlink()
    original = best.read_bytes()
    best.write_bytes((control / best.name).read_bytes())
    with pytest.raises(ValueError, match="Changed pending"):
        fit(split, True)
    best.write_bytes(original)
    resumed = fit(split, True)
    assert expected["history"] == resumed["history"]
    assert expected["best_epoch"] == resumed["best_epoch"] == 2
    a, b = [
        torch.load(path / last, map_location="cpu", weights_only=True)
        for path in (control, split)
    ]
    assert a["global_step"] == b["global_step"] == 4
    for state, root in ((a, control), (b, split)):
        assert state.pop("best_checkpoint_sha256") == file_sha256(root / best.name)
        assert state.pop("previous_best_sha256")
    _compare(a, b)
    merged = load_file(expected["merged_weights"])
    _compare(merged, load_file(resumed["merged_weights"]))
    key = next(k for k in merged if k.endswith("layers.0.linear1.weight"))
    assert not torch.equal(merged[key], load_file(str(base))[key])
