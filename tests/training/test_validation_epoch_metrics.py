from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint
import torch
from torch.utils.data import DataLoader, TensorDataset

from scripts.train_crnn import TelemetryTrackerCallback
from src.training.callbacks import LiveMetricsCallback
from src.training.run_manifest import RunManifest
from src.training.trainer import CRNNLightningModule, VALIDATION_METRIC_VERSION


class FixtureCRNN(torch.nn.Module):
    """Deterministic logits from fixture channels with a trainable scalar."""

    def __init__(self, **kwargs: object) -> None:
        super().__init__()
        self.bias = torch.nn.Parameter(torch.tensor(0.0))

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Decode independent fret and occupancy fixture channels."""
        batch, _, frames = features.shape
        fret = torch.full((batch, frames, 6, 22), -10.0) + self.bias
        occupancy = torch.full((batch, frames, 6), -10.0) + self.bias
        fret[:, :, 0, 4] = features[:, 0, :] * 20 - 10 + self.bias
        occupancy[:, :, 0] = features[:, 1, :] * 20 - 10 + self.bias
        return occupancy, fret


def validation_fixture() -> TensorDataset:
    """Return one correct sparse window, one missed dense window and silence."""
    features = torch.zeros(3, 10, 168)
    labels = torch.zeros(3, 10, 6, 20)
    labels[0, 2, 0, 3] = 1
    labels[1, :9, 0, 3] = 1
    features[0, 2, 0] = 1
    features[:, :, 1] = labels[:, :, 0, 3]
    return TensorDataset(features, labels)


class TestValidationEpochMetrics:
    """Checkpoint-selection F1 must be independent of validation batch grouping."""

    @pytest.mark.parametrize("batch_size", [1, 2, 3])
    def test_real_lightning_validation_pools_counts(
        self, monkeypatch: pytest.MonkeyPatch, batch_size: int, tmp_path: Path
    ) -> None:
        monkeypatch.setattr("src.training.trainer.GuitarTabCRNN", FixtureCRNN)
        model = CRNNLightningModule(compile_model=False)
        trainer = pl.Trainer(
            accelerator="cpu",
            logger=False,
            enable_checkpointing=False,
            enable_progress_bar=False,
            default_root_dir=tmp_path,
        )
        loader = DataLoader(validation_fixture(), batch_size=batch_size)
        result = trainer.validate(model, loader, verbose=False)[0]
        assert result["val_f1_frets"] == pytest.approx(2 / 11)
        assert result["val_f1_onset"] == pytest.approx(2 / 3)
        assert result["val_f1_string_occupancy"] == 1
        again = trainer.validate(model, loader, verbose=False)[0]
        assert again == result
        assert "validation_counts" not in model.state_dict()
        assert "validation_counts" not in dict(model.named_buffers())

    def test_callbacks_observe_current_epoch_after_sanity_check(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.setattr("src.training.trainer.GuitarTabCRNN", FixtureCRNN)
        model = CRNNLightningModule(compile_model=False, learning_rate=1e-8)
        manifest = RunManifest(
            run_id="fixture",
            dataset_path="fixture",
            dataset_sha256="0" * 64,
            splits={},
            split_hashes={},
        )
        telemetry = TelemetryTrackerCallback(manifest, tmp_path / "manifest.json")
        live = LiveMetricsCallback(output_path=tmp_path / "live.json")
        checkpoint = ModelCheckpoint(
            dirpath=tmp_path / "checkpoints", monitor="val_f1_frets", mode="max"
        )
        trainer = pl.Trainer(
            accelerator="cpu",
            max_epochs=1,
            logger=False,
            enable_progress_bar=False,
            callbacks=[telemetry, live, checkpoint],
            num_sanity_val_steps=2,
            default_root_dir=tmp_path,
        )
        loader = DataLoader(validation_fixture(), batch_size=2)
        trainer.fit(model, loader, loader)
        assert len(manifest.epoch_history) == 1
        epoch = manifest.epoch_history[0]
        assert epoch.val_f1_frets == pytest.approx(2 / 11)
        assert epoch.val_f1_onset == pytest.approx(2 / 3)
        assert epoch.val_f1_string_occupancy == 1
        entries = [entry for entry in live.metrics_history if entry.get("is_val")]
        assert len(entries) == 1
        assert entries[0]["val_f1_frets"] == pytest.approx(2 / 11)
        assert checkpoint.best_model_score == pytest.approx(2 / 11)
        saved = torch.load(checkpoint.best_model_path, weights_only=False)
        assert saved["validation_metric_version"] == VALIDATION_METRIC_VERSION

    def test_no_cross_window_onset_credit(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr("src.training.trainer.GuitarTabCRNN", FixtureCRNN)
        model = CRNNLightningModule(compile_model=False)
        features = torch.zeros(2, 4, 168)
        labels = torch.zeros(2, 4, 6, 20)
        features[0, 3, 0] = 1
        labels[1, 0, 0, 3] = 1
        logged = {}
        monkeypatch.setattr(
            model,
            "log",
            lambda key, value, **kwargs: logged.update({key: float(value)}),
        )
        model.on_validation_epoch_start()
        model.validation_step((features, labels), 0)
        model.on_validation_epoch_end()
        assert logged["val_f1_onset"] == 0

    def test_distributed_counts_are_reduced_before_ratio(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr("src.training.trainer.GuitarTabCRNN", FixtureCRNN)
        model = CRNNLightningModule(compile_model=False)
        model.validation_counts.copy_(torch.tensor([1, 0, 0, 1, 1, 1, 1, 0, 0]))
        model.validation_batches.fill_(1)
        logged = {}
        monkeypatch.setattr(
            model,
            "log",
            lambda key, value, **kwargs: logged.update({key: float(value)}),
        )

        def reduce(value: torch.Tensor, **kwargs: object) -> None:
            if value.numel() == 9:
                value.add_(torch.tensor([0, 0, 9, 0, 0, 1, 9, 0, 0]))
            else:
                value.add_(1)

        with patch("torch.distributed.is_initialized", return_value=True), patch(
            "torch.distributed.all_reduce", side_effect=reduce
        ):
            model.on_validation_epoch_end()
        assert logged["val_f1_frets"] == pytest.approx(2 / 11)
        assert logged["val_f1_onset"] == pytest.approx(2 / 3)
        assert model.validation_counts[2] == 0

    def test_empty_validation_rejects_checkpoint_selection(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr("src.training.trainer.GuitarTabCRNN", FixtureCRNN)
        model = CRNNLightningModule(compile_model=False)
        with pytest.raises(ValueError, match="Empty validation"):
            model.on_validation_epoch_end()

    @pytest.mark.parametrize("value", [float("nan"), float("inf")])
    def test_nonfinite_model_output_rejects_validation(
        self, monkeypatch: pytest.MonkeyPatch, value: float
    ) -> None:
        monkeypatch.setattr("src.training.trainer.GuitarTabCRNN", FixtureCRNN)
        model = CRNNLightningModule(compile_model=False)
        model.crnn.bias.data.fill_(value)
        features, labels = validation_fixture().tensors
        with pytest.raises(ValueError, match="Nonfinite"):
            model.validation_step((features, labels), 0)
        assert model.validation_batches == 0
