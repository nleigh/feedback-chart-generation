from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np
import pytest
import pytorch_lightning as pl
import torch
from torch.utils.data import DataLoader

from src.training.augmentation import CRNNDataset, VALIDATION_WINDOW_VERSION
from src.training.trainer import CRNNLightningModule


def write_corpus(path: Path) -> None:
    """Write short, exact-size and trailing-window arrays with identifiable frames."""
    with h5py.File(path, "w") as corpus:
        features = corpus.create_group("features")
        labels = corpus.create_group("labels")
        for name, frames in [("short", 1), ("exact", 8), ("tail", 19)]:
            values = np.repeat(
                (-80 + np.arange(frames) * 0.1)[:, None], 168, axis=1
            ).astype(np.float32)
            target = np.zeros((frames, 6, 20), dtype=np.int8)
            target[-1, 0, 3] = 1
            features.create_dataset(name, data=values)
            labels.create_dataset(name, data=target)


class TestValidationWindowCoverage:
    """Every selected validation frame appears exactly once without synthetic padding."""

    def test_reassembles_all_source_frames_and_labels(self, tmp_path: Path) -> None:
        path = tmp_path / "corpus.h5"
        write_corpus(path)
        dataset = CRNNDataset(
            str(path),
            sequence_length=8,
            stride=8,
            augment=False,
            balance=False,
            complete_coverage=True,
        )
        assert len(dataset) == 5
        assert dataset.coverage_report["version"] == VALIDATION_WINDOW_VERSION
        with h5py.File(path, "r") as source:
            for name in source["features"]:
                windows = [
                    dataset[i]
                    for i, entry in enumerate(dataset.indices)
                    if entry[0] == name
                ]
                assert torch.equal(
                    torch.cat([f for f, _ in windows]),
                    torch.from_numpy(source["features"][name][:]),
                )
                assert torch.equal(
                    torch.cat([y for _, y in windows]),
                    torch.from_numpy(source["labels"][name][:]),
                )
                coverage = dataset.coverage_report["arrangements"][name]
                assert coverage["source_frames"] == coverage["covered_frames"]
        assert sum(int(labels.sum()) for _, labels in dataset) == 3

    def test_training_window_policy_is_preserved(self, tmp_path: Path) -> None:
        path = tmp_path / "corpus.h5"
        write_corpus(path)
        dataset = CRNNDataset(
            str(path), sequence_length=8, stride=4, augment=False, balance=False
        )
        assert dataset.indices == [
            ("exact", 0, 8),
            ("tail", 0, 8),
            ("tail", 4, 12),
            ("tail", 8, 16),
        ]

    @pytest.mark.parametrize(
        "options",
        [
            {"augment": True},
            {"balance": True},
            {"stride": 4},
            {"sequence_length": 0},
            {"stride": True},
        ],
    )
    def test_incompatible_policy_fails_before_io(
        self, options: dict, tmp_path: Path
    ) -> None:
        kwargs = dict(
            sequence_length=8,
            stride=8,
            augment=False,
            balance=False,
            complete_coverage=True,
        )
        kwargs.update(options)
        with pytest.raises(ValueError):
            CRNNDataset(str(tmp_path / "absent.h5"), **kwargs)

    @pytest.mark.parametrize("names", [{"missing"}, set()])
    def test_missing_or_empty_selection_cannot_claim_coverage(
        self, tmp_path: Path, names: set[str]
    ) -> None:
        path = tmp_path / "corpus.h5"
        write_corpus(path)
        with pytest.raises(ValueError):
            CRNNDataset(
                str(path),
                sequence_length=8,
                stride=8,
                augment=False,
                balance=False,
                complete_coverage=True,
                dataset_names=names,
            )

    def test_actual_model_handles_short_windows_and_frame_weighted_loss(
        self, tmp_path: Path
    ) -> None:
        path = tmp_path / "corpus.h5"
        write_corpus(path)
        dataset = CRNNDataset(
            str(path),
            sequence_length=8,
            stride=8,
            augment=False,
            balance=False,
            complete_coverage=True,
        )
        loader = DataLoader(dataset, batch_size=1)
        model = CRNNLightningModule(compile_model=False).eval()
        weighted_loss = 0.0
        frames = 0
        with patch.object(model, "log"), torch.no_grad():
            for index, batch in enumerate(loader):
                count = batch[0].shape[1]
                weighted_loss += float(model.validation_step(batch, index)) * count
                frames += count
        trainer = pl.Trainer(
            accelerator="cpu",
            logger=False,
            enable_checkpointing=False,
            enable_progress_bar=False,
            default_root_dir=tmp_path,
        )
        result = trainer.validate(model, loader, verbose=False)[0]
        assert frames == 28
        assert int(model.validation_batches) == 5
        assert result["val_loss"] == pytest.approx(weighted_loss / frames, rel=1e-6)
