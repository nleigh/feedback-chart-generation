"""Three-head parity across serving windows and invalid-model rejection."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch import nn
from src.ml.attack_inference import infer_both_heads
from src.ml.release_inference import infer_release_heads


class ReleaseFixture(nn.Module):
    """Produce window-dependent probabilities to exercise overlap blending."""

    release_head_enabled = True

    def __init__(self):
        super().__init__()
        self.calls = 0

    def forward(self, x):
        self.calls += 1
        frames = x.shape[-1]
        start = (
            x[:, :6].transpose(1, 2)
            + torch.arange(frames, device=x.device)[None, :, None] / 10
        )
        return start, start.unsqueeze(-1).expand(-1, -1, -1, 22), -start


class PairFixture(nn.Module):
    """Select either event head alongside unchanged frets."""

    def __init__(self, source, event=0):
        super().__init__()
        self.source = source
        self.event = event

    def forward(self, x):
        heads = self.source(x)
        return heads[self.event], heads[1]


class TestReleaseInference:
    @pytest.mark.parametrize(
        "frames,overlap", [(5, 3), (10, 3), (11, 3), (18, 3), (23, 3), (23, 0), (23, 9)]
    )
    def test_exact_parity_and_single_pass(self, frames, overlap):
        features = np.tile(np.linspace(-2, 2, frames, dtype=np.float32), (168, 1))
        model = ReleaseFixture().eval()
        frets, starts, releases = infer_release_heads(features, model, 10, overlap)
        assert model.calls == (
            1 if frames <= 10 else len(range(0, frames, 10 - overlap))
        )
        expected_frets, expected_starts = infer_both_heads(
            features, PairFixture(model), 10, overlap
        )
        _, expected_releases = infer_both_heads(
            features, PairFixture(model, 2), 10, overlap
        )
        np.testing.assert_array_equal(frets, expected_frets)
        np.testing.assert_array_equal(starts, expected_starts)
        np.testing.assert_array_equal(releases, expected_releases)
        assert not model.training
        assert not model._forward_hooks

    @pytest.mark.parametrize(
        "frames,chunk,overlap",
        [(0, 10, 3), (2, True, 0), (2, 10, True), (2, 10, 10), (2, 0, 0), (2, 10, -1)],
    )
    def test_invalid_windows_rejected_before_forward(self, frames, chunk, overlap):
        model = ReleaseFixture().eval()
        with pytest.raises(ValueError):
            infer_release_heads(np.zeros((168, frames)), model, chunk, overlap)
        assert model.calls == 0

    @pytest.mark.parametrize(
        "fault", ["training", "disabled", "missing", "shape", "nonfinite"]
    )
    def test_invalid_model_or_heads(self, fault):
        model = ReleaseFixture().eval()
        if fault == "training":
            model.train()
        elif fault == "disabled":
            model.release_head_enabled = False
        else:
            original = model.forward

            def changed(x):
                outputs = list(original(x))
                if fault == "missing":
                    return outputs[:2]
                if fault == "shape":
                    outputs[2] = outputs[2][:, :-1]
                if fault == "nonfinite":
                    outputs[2] = torch.full_like(outputs[2], float("inf"))
                return outputs

            model.forward = changed
        with pytest.raises(ValueError):
            infer_release_heads(np.zeros((168, 5)), model)
        assert not model._forward_hooks
