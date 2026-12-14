"""Exact probability parity for every declared head and serving window shape."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from torch import nn

from src.ml import attack_inference as inference
from src.ml.attack_inference import infer_both_heads
from src.ml import crnn_transcriber as model_module
from src.ml.crnn_transcriber import transcribe_guitar_logits_chunked
from src.ml.release_inference import infer_release_heads


class DeclaredFixture(nn.Module):
    """Make every coordinate and window position affect predicted values."""

    def __init__(self, *, attack: bool, release: bool) -> None:
        super().__init__()
        self.attack_head_enabled = attack
        self.release_head_enabled = release
        self.calls = 0

    def forward(self, value: torch.Tensor) -> tuple[torch.Tensor, ...]:
        self.calls += 1
        frames = value.shape[-1]
        starts = value[:, :6].transpose(1, 2) + torch.arange(frames)[None, :, None] / 10
        frets = starts.unsqueeze(-1) + torch.arange(22)[None, None, None, :] / 20
        outputs = (starts, frets)
        if self.release_head_enabled:
            outputs += (-starts,)
        if self.attack_head_enabled:
            outputs += (
                2 * starts.unsqueeze(-1) - torch.arange(20)[None, None, None, :] / 10,
            )
        return outputs


class PairProjection(nn.Module):
    """Expose selected logits through the existing serving reference paths."""

    def __init__(
        self, source: nn.Module, *, event: int = 0, attack_as_frets: bool = False
    ) -> None:
        super().__init__()
        self.source = source
        self.event = event
        self.attack_as_frets = attack_as_frets

    def forward(self, value: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        outputs = self.source(value)
        frets = outputs[1]
        if self.attack_as_frets:
            attacks = outputs[-1]
            frets = torch.cat(
                (
                    torch.zeros_like(attacks[..., :1]),
                    attacks,
                    torch.zeros_like(attacks[..., :1]),
                ),
                dim=-1,
            )
        return outputs[self.event], frets


class TestDeclaredHeadInference:
    """Verify optional head combinations, exact blending and rejection paths."""

    @pytest.mark.parametrize(
        "attack,release", [(False, False), (True, False), (False, True), (True, True)]
    )
    @pytest.mark.parametrize(
        "frames,overlap",
        [(1, 0), (5, 3), (10, 3), (11, 3), (19, 1), (23, 0), (23, 3), (23, 9)],
    )
    def test_exact_serving_parity_and_single_pass(
        self, attack: bool, release: bool, frames: int, overlap: int
    ) -> None:
        features = np.tile(np.linspace(-2, 2, frames, dtype=np.float32), (168, 1))
        source = DeclaredFixture(attack=attack, release=release).eval()
        result = inference.infer_declared_heads(features, source, 10, overlap)
        assert source.calls == (
            1 if frames <= 10 else len(range(0, frames, 10 - overlap))
        )
        assert set(result) == {"frets", "onsets"} | (
            {"releases"} if release else set()
        ) | ({"attacks"} if attack else set())
        expected_frets, expected_onsets = infer_both_heads(
            features, PairProjection(source), 10, overlap
        )
        np.testing.assert_array_equal(result["frets"], expected_frets)
        np.testing.assert_array_equal(result["onsets"], expected_onsets)
        if attack:
            expected = transcribe_guitar_logits_chunked(
                features, PairProjection(source, attack_as_frets=True), 10, overlap
            )
            np.testing.assert_allclose(
                result["attacks"],
                expected,
                rtol=2 * np.finfo(np.float32).eps,
                atol=0,
            )
            assert result["attacks"].shape == (frames, 6, 20)
        if release:
            _, expected = infer_both_heads(
                features, PairProjection(source, event=2), 10, overlap
            )
            np.testing.assert_array_equal(result["releases"], expected)
            if not attack:
                frets, onsets, releases = infer_release_heads(
                    features, source, 10, overlap
                )
                for name, expected in zip(
                    ("frets", "onsets", "releases"), (frets, onsets, releases)
                ):
                    np.testing.assert_array_equal(result[name], expected)
        assert not source.training
        assert not source._forward_hooks

    @pytest.mark.parametrize(
        "fault",
        [
            "training",
            "child_training",
            "missing_flag",
            "integer_flag",
            "missing_head",
            "extra_head",
            "attack_shape",
            "fret_shape",
            "onset_shape",
            "release_shape",
            "nonfinite",
            "float64",
            "nontensor",
        ],
    )
    def test_invalid_declarations_and_outputs(self, fault: str) -> None:
        source = DeclaredFixture(attack=True, release=True).eval()
        original = source.forward
        if fault == "training":
            source.train()
        elif fault == "child_training":
            source.child = nn.Dropout()
        elif fault == "missing_flag":
            del source.attack_head_enabled
        elif fault == "integer_flag":
            source.attack_head_enabled = 1
        else:

            def broken(value: torch.Tensor) -> Any:
                outputs = list(original(value))
                if fault == "missing_head":
                    return outputs[:-1]
                if fault == "extra_head":
                    return outputs + [outputs[-1]]
                index = {
                    "attack_shape": 3,
                    "fret_shape": 1,
                    "onset_shape": 0,
                    "release_shape": 2,
                }.get(fault)
                if index is not None:
                    outputs[index] = outputs[index][:, :-1]
                elif fault == "nonfinite":
                    outputs[-1] = torch.full_like(outputs[-1], float("nan"))
                elif fault == "float64":
                    outputs[-1] = outputs[-1].double()
                elif fault == "nontensor":
                    outputs[-1] = None
                return outputs

            source.forward = broken
        with pytest.raises(ValueError):
            inference.infer_declared_heads(np.zeros((168, 5), dtype=np.float32), source)
        assert not source._forward_hooks

    @pytest.mark.parametrize(
        "frames,chunk,overlap",
        [(0, 10, 3), (2, True, 0), (2, 10, True), (2, 10, 10), (2, 0, 0), (2, 10, -1)],
    )
    def test_invalid_windows_before_forward(
        self, frames: int, chunk: Any, overlap: Any
    ) -> None:
        source = DeclaredFixture(attack=True, release=False).eval()
        with pytest.raises(ValueError):
            inference.infer_declared_heads(
                np.zeros((168, frames)), source, chunk, overlap
            )
        assert source.calls == 0

    @pytest.mark.parametrize(
        "features",
        [
            np.zeros((167, 5)),
            np.zeros((168, 5), dtype=complex),
            np.full((168, 5), np.inf),
            np.full((168, 5), "bad"),
            None,
        ],
    )
    def test_invalid_features_before_forward(self, features: Any) -> None:
        source = DeclaredFixture(attack=True, release=False).eval()
        with pytest.raises(ValueError):
            inference.infer_declared_heads(features, source)
        assert source.calls == 0

    def test_loader_declares_heads_and_stays_on_cpu(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        calls: list[dict[str, Any]] = []
        source = DeclaredFixture(attack=True, release=True)

        def construct(dim: int, **kwargs: Any) -> nn.Module:
            assert dim == 1280
            assert kwargs == {"attack_head_enabled": True, "release_head_enabled": True}
            return source

        def load(model: nn.Module, path: Path, **kwargs: Any) -> None:
            assert model is source and path == tmp_path / "fixture.ckpt"
            calls.append(kwargs)

        monkeypatch.setattr(inference, "GuitarTabCRNN", construct)
        monkeypatch.setattr(inference, "load_checkpoint_state", load)
        loaded = inference.load_declared_head_model(
            tmp_path / "fixture.ckpt", attack_enabled=True, release_enabled=True
        )
        assert loaded is source and not loaded.training
        assert calls == [
            {
                "expected_auxiliary_role": "note_start",
                "expected_attack_head": True,
                "expected_release_head": True,
            }
        ]
        with pytest.raises(ValueError):
            inference.load_declared_head_model(
                tmp_path / "fixture.ckpt", attack_enabled=1
            )

    def test_real_checkpoint_roundtrip_and_capture(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        for key, value in {
            "TRANSFORMER_D_MODEL": 24,
            "TRANSFORMER_NHEAD": 4,
            "TRANSFORMER_LAYERS": 1,
            "TRANSFORMER_DIM_FEEDFORWARD": 48,
        }.items():
            monkeypatch.setattr(model_module, key, value)
        source = model_module.GuitarTabCRNN(
            1280, attack_head_enabled=True, release_head_enabled=True
        ).eval()
        checkpoint = {
            "state_dict": source.state_dict(),
            "auxiliary_role": "note_start",
            "auxiliary_target_contract": "canonical-note-start-frames-v1",
            "release_head_enabled": True,
            "release_target_contract": "canonical-note-release-frames-v1",
            "attack_head_enabled": True,
            "attack_target_contract": "canonical-string-fret-start-frames-v1",
            "attack_loss_contract": "string-fret-start-weighted-bce-v1",
            "attack_head_shape": [6, 20],
            "attack_loss_weight": 0.1,
            "attack_positive_weight": 7,
        }
        path = tmp_path / "real.ckpt"
        torch.save(checkpoint, path)
        restored = inference.load_declared_head_model(
            path, attack_enabled=True, release_enabled=True
        )
        assert next(restored.parameters()).device.type == "cpu"
        features = np.zeros((168, 11), dtype=np.float32)
        before = inference.infer_declared_heads(features, source, 8, 3)
        after = inference.infer_declared_heads(features, restored, 8, 3)
        for name in before:
            np.testing.assert_array_equal(before[name], after[name])
        with pytest.raises(ValueError, match="attack head"):
            inference.load_declared_head_model(
                path, attack_enabled=False, release_enabled=True
            )
        checkpoint["state_dict"] = {
            key: value
            for key, value in source.state_dict().items()
            if not key.startswith("attack_fc.")
        }
        torch.save(checkpoint, path)
        with pytest.raises(ValueError, match="Missing checkpoint keys"):
            inference.load_declared_head_model(
                path, attack_enabled=True, release_enabled=True
            )
