"""Observed CRNN development windows and checkpoint provenance."""

from __future__ import annotations

from pathlib import Path

import h5py
import pytest
from torch.utils.data import DataLoader

from src.training.augmentation import CRNNDataset
from src.training.crnn_exposure import TracedWindows, WindowExposure
from tests.training.test_validation_window_coverage import write_corpus


def _windows(root: Path) -> TracedWindows:
    path = root / "data.h5"
    write_corpus(path)
    with h5py.File(path) as h5:
        names = set(h5["features"]) - {"short"}
    dataset = CRNNDataset(
        str(path), sequence_length=2, stride=2, augment=False, dataset_names=names
    )
    return TracedWindows(dataset, names)


def test_missing_and_duplicate_slots(tmp_path: Path) -> None:
    windows = _windows(tmp_path)
    with pytest.raises(ValueError, match="frozen split"):
        TracedWindows(windows.dataset, {*windows.names, "short"})
    audit = WindowExposure(windows)
    batch = next(iter(DataLoader(windows, batch_size=2)))
    audit.observe(batch)
    with pytest.raises(ValueError, match="Incomplete"):
        audit.finish()
    with pytest.raises(ValueError, match="Duplicate"):
        audit.observe(batch)
    batch["window"][0] = '[0,"held-out",0,2]'
    with pytest.raises(ValueError, match="unexpected"):
        WindowExposure(windows).observe(batch)


def test_balanced_slots_and_limited_execution(tmp_path: Path) -> None:
    windows = _windows(tmp_path)
    assert len(windows) > len(windows.dataset.indices)
    audit = WindowExposure(windows)
    limited = WindowExposure(windows, 1)
    for i, batch in enumerate(DataLoader(windows, batch_size=1)):
        if i == 0:
            limited.observe(batch)
        audit.observe(batch)
    assert len(limited.finish()["unseen_arrangements"]) == 1
    assert audit.finish()["examples"] == len(windows)


def test_observed_steps_exclude_sanity_batches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise collation, real Lightning callbacks and limited epoch accounting."""
    import pytorch_lightning as pl
    from src.training.run_manifest import RunManifest
    from src.training.trainers.crnn import _ObservedCRNN, TelemetryTrackerCallback
    from tests.training.test_validation_epoch_metrics import FixtureCRNN

    monkeypatch.setattr("src.training.trainer.GuitarTabCRNN", FixtureCRNN)
    windows = _windows(tmp_path)
    loader = DataLoader(windows, batch_size=1)
    model = _ObservedCRNN(compile_model=False)
    model.train_exposure = WindowExposure(windows, 3)
    model.val_exposure = WindowExposure(windows, 2)
    manifest = RunManifest(
        run_id="fixture",
        dataset_path="fixture",
        dataset_sha256="0" * 64,
        splits={},
        split_hashes={},
        hyperparameters={"observed_epochs": []},
    )
    trainer = pl.Trainer(
        accelerator="cpu",
        max_epochs=2,
        limit_train_batches=3,
        limit_val_batches=2,
        callbacks=[TelemetryTrackerCallback(manifest, tmp_path / "manifest.json")],
        num_sanity_val_steps=1,
        enable_checkpointing=False,
        logger=False,
        enable_progress_bar=False,
        default_root_dir=tmp_path,
    )
    trainer.fit(model, loader, loader)
    observed = manifest.hyperparameters["observed_epochs"]
    assert [e["epoch"] for e in observed] == [0, 1]
    for epoch in observed:
        assert epoch["train"]["examples"] == 3
        assert epoch["val"]["examples"] == 2
