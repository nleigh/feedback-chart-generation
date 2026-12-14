"""Checkpoint admission regressions across serving and verification paths."""

from __future__ import annotations


import pytest
import torch
from torch import nn

from src.models.checkpoint_state import (
    load_checkpoint_state,
    normalize_checkpoint_state,
)


class TinyModel(nn.Module):
    """Small deterministic stand-in for testing loader behavior, not CRNN quality."""

    inputs: list[torch.Tensor] = []

    def __init__(self, **_kwargs) -> None:
        super().__init__()
        self.linear = nn.Linear(3, 2)

    def forward(self, value):
        self.inputs.append(value.detach().clone())
        result = self.linear(value.mean(dim=-1)[:, :3])
        return result, result


class TestCheckpointState:
    """Reject partial state before mutation and preserve supported wrapper parity."""

    @pytest.mark.parametrize(
        "prefix",
        [
            "",
            "crnn.",
            "model.",
            "_orig_mod.",
            "crnn._orig_mod.",
            "module._orig_mod.model.",
        ],
    )
    @pytest.mark.parametrize("envelope", [None, "state_dict", "model_state_dict"])
    def test_supported_wrappers_preserve_nonzero_outputs(
        self, tmp_path, prefix, envelope
    ) -> None:
        model = TinyModel().eval()
        source = {
            prefix + key: value.clone() for key, value in model.state_dict().items()
        }
        source[prefix + "bce_loss.pos_weight"] = torch.ones(1)
        source[prefix + "positive_weight"] = torch.ones(1)
        checkpoint = {envelope: source} if envelope else source
        path = tmp_path / "model.pt"
        torch.save(checkpoint, path)
        restored = TinyModel().eval()
        load_checkpoint_state(restored, path)
        inputs = torch.arange(15, dtype=torch.float32).reshape(1, 3, 5)
        assert torch.equal(model(inputs)[0], restored(inputs)[0])

    @pytest.mark.parametrize(
        "problem",
        [
            "missing",
            "unknown",
            "collision",
            "shape",
            "dtype",
            "nan",
            "inf",
            "not_tensor",
            "ambiguous",
        ],
    )
    def test_bad_state_cannot_partially_mutate_model(self, tmp_path, problem) -> None:
        target = TinyModel()
        before = {key: value.clone() for key, value in target.state_dict().items()}
        state = {key: torch.ones_like(value) for key, value in before.items()}
        if problem == "missing":
            state.pop("linear.bias")
        elif problem == "unknown":
            state["unrelated_extra_key"] = torch.ones(1)
        elif problem == "collision":
            state["model.linear.weight"] = state["linear.weight"]
        elif problem == "shape":
            state["linear.bias"] = torch.ones(7)
        elif problem == "dtype":
            state["linear.bias"] = torch.ones(2, dtype=torch.int64)
        elif problem in {"nan", "inf"}:
            state["linear.bias"][0] = float(problem)
        elif problem == "not_tensor":
            state["linear.bias"] = [1, 2]
        checkpoint = (
            {"state_dict": state, "model_state_dict": state}
            if problem == "ambiguous"
            else state
        )
        path = tmp_path / "invalid.pt"
        torch.save(checkpoint, path)
        with pytest.raises(ValueError):
            load_checkpoint_state(target, path)
        for key, value in target.state_dict().items():
            assert torch.equal(value, before[key])

    def test_actual_torch_compile_export_loads_unwrapped(self, tmp_path) -> None:
        original = nn.Linear(3, 2).eval()
        compiled = torch.compile(original, backend="eager")
        path = tmp_path / "compiled.pt"
        torch.save(compiled.state_dict(), path)
        target = nn.Linear(3, 2).eval()
        load_checkpoint_state(target, path)
        inputs = torch.tensor([[1.0, -2.0, 3.0]])
        assert torch.equal(compiled(inputs), target(inputs))

    @pytest.mark.parametrize(
        "checkpoint", [None, [], {"state_dict": []}, {1: torch.ones(1)}]
    )
    def test_malformed_state_is_rejected(self, checkpoint) -> None:
        with pytest.raises(ValueError):
            normalize_checkpoint_state(checkpoint, {"weight": torch.ones(1)})

    def test_serving_and_loader_use_identical_admission(self, tmp_path) -> None:
        from src.ml.crnn_transcriber import _load_model_state

        path = tmp_path / "compiled.pt"
        source = TinyModel()
        torch.save(
            {
                "state_dict": {
                    "crnn._orig_mod." + k: v for k, v in source.state_dict().items()
                }
            },
            path,
        )
        serving = TinyModel()
        _load_model_state(serving, str(path))
        direct = TinyModel()
        load_checkpoint_state(direct, path)
        for key, value in serving.state_dict().items():
            assert torch.equal(value, direct.state_dict()[key])
