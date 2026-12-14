"""Release-head loss, gradients and checkpoint admission."""

from __future__ import annotations

import math
from pathlib import Path
import pytest
import torch
from torch import nn
from src.training import trainer as training
from src.models.checkpoint_state import (
    checkpoint_release_enabled,
    load_checkpoint_state,
)
from src.ml import crnn_transcriber as model


class TinyReleaseHeads(nn.Module):
    """Independent learnable outputs expose each loss gradient."""

    def __init__(self, **kwargs):
        super().__init__()
        self.start = nn.Parameter(torch.zeros(()))
        self.fret = nn.Parameter(torch.zeros(()))
        self.release = nn.Parameter(torch.zeros(()))

    def forward(self, x):
        batch, _, frames = x.shape
        return (
            self.start.expand(batch, frames, 6),
            self.fret.expand(batch, frames, 6, 22),
            self.release.expand(batch, frames, 6),
        )


class TestReleaseTraining:
    def module(self, monkeypatch, **kwargs):
        """Create a small module using the real trainer loss path."""
        monkeypatch.setattr(training, "GuitarTabCRNN", TinyReleaseHeads)
        return training.CRNNLightningModule(
            compile_model=False,
            auxiliary_role="note_start",
            auxiliary_positive_weight=43,
            release_loss_weight=0.25,
            release_positive_weight=7,
            **kwargs,
        )

    def test_release_loss_reaches_independent_head(self, monkeypatch):
        module = self.module(monkeypatch, onset_loss_weight=0, fret_loss_weight=0)
        releases = torch.zeros(1, 4, 6)
        releases[0, 2, 0] = 1
        batch = (
            torch.zeros(1, 4, 168),
            torch.zeros(1, 4, 6, 20),
            torch.zeros(1, 4, 6),
            releases,
        )
        loss = module.training_step(batch, 0)
        assert loss.item() == pytest.approx(0.25 * math.log(2) * (23 + 7) / 24)
        loss.backward()
        assert module.crnn.release.grad.item() == pytest.approx(
            0.25 * (23 - 7) * 0.5 / 24
        )
        assert module.crnn.start.grad.item() == 0
        assert module.crnn.fret.grad.item() == 0
        silent = list(batch)
        silent[3] = torch.zeros_like(releases)
        assert module.training_step(tuple(silent), 0).item() == pytest.approx(
            0.25 * math.log(2)
        )

    def test_checkpoint_role_roundtrip_and_mismatch(self, monkeypatch):
        module = self.module(monkeypatch)
        checkpoint = {"hyper_parameters": dict(module.hparams)}
        module.on_save_checkpoint(checkpoint)
        assert checkpoint_release_enabled(checkpoint)
        module.on_load_checkpoint(checkpoint)
        for change in [
            {"release_head_enabled": False},
            {"release_target_contract": "wrong"},
            {"release_head_enabled": 1},
        ]:
            with pytest.raises(ValueError):
                module.on_load_checkpoint({**checkpoint, **change})
        with pytest.raises(ValueError):
            module.on_load_checkpoint({})

    def test_malformed_release_batch_rejected(self, monkeypatch):
        module = self.module(monkeypatch)
        batch = (torch.zeros(1, 4, 168), torch.zeros(1, 4, 6, 20), torch.zeros(1, 4, 6))
        for tail in [
            (),
            (torch.zeros(1, 3, 6),),
            (torch.full((1, 4, 6), float("nan")),),
        ]:
            with pytest.raises(ValueError):
                module.training_step(batch + tail, 0)

    @pytest.mark.parametrize(
        "values",
        [
            {"release_loss_weight": -1},
            {"release_loss_weight": True},
            {"release_loss_weight": float("nan")},
            {"release_loss_weight": 1},
            {"release_loss_weight": 1, "release_positive_weight": 0},
            {"release_positive_weight": 1},
        ],
    )
    def test_invalid_configuration(self, values):
        with pytest.raises(ValueError):
            training.CRNNLightningModule(compile_model=False, **values)

    def test_validation_pools_release_counts_and_rejects_nonfinite(self, monkeypatch):
        module = self.module(monkeypatch)
        logged = {}
        monkeypatch.setattr(
            module,
            "log",
            lambda name, value, **kw: logged.update({name: float(value.detach())}),
        )
        module.on_validation_epoch_start()
        releases = torch.zeros(1, 4, 6)
        releases[0, 2, 0] = 1
        batch = (
            torch.zeros(1, 4, 168),
            torch.zeros(1, 4, 6, 20),
            torch.zeros(1, 4, 6),
            releases,
        )
        module.validation_step(batch, 0)
        module.on_validation_epoch_end()
        assert logged["val_f1_note_release_1frame"] == pytest.approx(2 / 25)
        module.on_validation_epoch_start()
        assert module.release_counts.sum() == 0
        with torch.no_grad():
            module.crnn.release.fill_(float("nan"))
        with pytest.raises(ValueError, match="Nonfinite"):
            module.validation_step(batch, 0)

    def test_release_metric_persisted_in_manifest(self, tmp_path):
        import json
        from types import SimpleNamespace
        from scripts.train_crnn import TelemetryTrackerCallback
        from src.training.run_manifest import RunManifest

        manifest = RunManifest(
            run_id="fixture",
            dataset_path="fixture",
            dataset_sha256="fixture",
            splits={},
            split_hashes={},
        )
        path = tmp_path / "run.json"
        callback = TelemetryTrackerCallback(manifest, path)
        trainer = SimpleNamespace(
            sanity_checking=False,
            current_epoch=0,
            callback_metrics={"val_f1_note_release_1frame": torch.tensor(0.25)},
        )
        callback.on_validation_end(trainer, None)
        assert (
            json.loads(path.read_text())["epoch_history"][0][
                "val_f1_note_release_1frame"
            ]
            == 0.25
        )

    def test_real_optional_head_and_strict_load(self, monkeypatch, tmp_path: Path):
        for key, value in {
            "TRANSFORMER_D_MODEL": 24,
            "TRANSFORMER_NHEAD": 4,
            "TRANSFORMER_LAYERS": 1,
            "TRANSFORMER_DIM_FEEDFORWARD": 48,
        }.items():
            monkeypatch.setattr(model, key, value)
        dim = model._compute_rnn_input_dim(model.N_BINS_CQT)
        torch.manual_seed(7)
        base = model.GuitarTabCRNN(dim).eval()
        torch.manual_seed(7)
        extended = model.GuitarTabCRNN(dim, release_head_enabled=True).eval()
        x = torch.zeros(1, 168, 8)
        original = base(x)
        outputs = extended(x)
        assert len(original) == 2 and len(outputs) == 3
        for before, after in zip(original, outputs):
            torch.testing.assert_close(before, after, rtol=0, atol=0)
        assert outputs[2].shape == (1, 8, 6)
        outputs[2].sum().backward()
        assert extended.release_fc.weight.grad.abs().sum() > 0
        assert next(extended.transformer.parameters()).grad.abs().sum() > 0
        checkpoint = {
            "state_dict": extended.state_dict(),
            "auxiliary_role": "note_start",
            "auxiliary_target_contract": "canonical-note-start-frames-v1",
            "release_head_enabled": True,
            "release_target_contract": "canonical-note-release-frames-v1",
        }
        path = tmp_path / "release.ckpt"
        torch.save(checkpoint, path)
        load_checkpoint_state(
            extended,
            path,
            expected_auxiliary_role="note_start",
            expected_release_head=True,
        )
        with pytest.raises(ValueError, match="release head"):
            load_checkpoint_state(base, path)

        raw_path = tmp_path / "raw.ckpt"
        torch.save(extended.state_dict(), raw_path)
        with pytest.raises(ValueError, match="release head"):
            load_checkpoint_state(extended, raw_path)
        with pytest.raises(ValueError, match="release head"):
            load_checkpoint_state(extended, raw_path, expected_release_head=True)
