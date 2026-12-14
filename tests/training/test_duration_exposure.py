"""Training-only duration derivation uses actual complete-window exposure."""

from __future__ import annotations

import json
import sys

import h5py
import numpy as np
import pytest

from scripts import train_crnn
from src.training.augmentation import CRNNDataset
from src.training import duration_exposure
from tests.training.test_attack_training import attack_dataset

__all__ = ["attack_dataset"]


class TestDurationExposure:
    """Audit before installing maps; exclude undeclared data and retain cycling."""

    def dataset(self, path, **kwargs):
        """Select complete training windows with source reference admission."""
        return CRNNDataset(
            str(path),
            sequence_length=4,
            stride=4,
            augment=False,
            dataset_names={"admitted"},
            auxiliary_role="note_start",
            cover_training_tails=True,
            **kwargs,
        )

    def test_actual_exposure_and_no_reserved_reads(self, attack_dataset, monkeypatch):
        original = h5py.Dataset.__getitem__

        def guarded(self, key):
            assert "reserved" not in self.name
            return original(self, key)

        monkeypatch.setattr(h5py.Dataset, "__getitem__", guarded)
        ds = self.dataset(attack_dataset)
        report = duration_exposure.configure_duration_weights(ds, {"admitted"})
        assert report["event_counts"] == [5, 0, 0]
        assert report["positive_exposures"] == [12, 0, 0]
        assert report["weights"] == pytest.approx([1, 1, 1])
        assert len(ds[0]) == 4
        with pytest.raises(ValueError, match="fresh"):
            duration_exposure.configure_duration_weights(ds, {"admitted"})

    def test_balanced_cycling_counts_repeats(self, attack_dataset):
        with h5py.File(attack_dataset, "a") as h:
            h.create_dataset(
                "features/silent", data=np.zeros((9, 168), dtype=np.float32)
            )
            labels = h.create_dataset(
                "labels/silent", data=np.zeros((9, 6, 20), dtype=np.int8)
            )
            labels.attrs["reference_notes"] = json.dumps([])
        names = {"admitted", "silent"}
        ds = CRNNDataset(
            str(attack_dataset),
            sequence_length=4,
            stride=4,
            augment=False,
            dataset_names=names,
            auxiliary_role="note_start",
            cover_training_tails=True,
        )
        report = duration_exposure.configure_duration_weights(ds, names)
        assert report["sampling_plan"]["mode"] == "balanced_cycle"
        assert report["positive_exposures"] == [18, 0, 0]
        assert len(ds) == 6

    def test_source_change_does_not_install_weights(self, attack_dataset, monkeypatch):
        ds = self.dataset(attack_dataset)
        calls = iter(["a" * 64, "b" * 64])
        monkeypatch.setattr(duration_exposure, "file_sha256", lambda path: next(calls))
        with pytest.raises(ValueError, match="changed"):
            duration_exposure.configure_duration_weights(ds, {"admitted"})
        assert ds.duration_weights is None and ds._duration_targets == {}

    def test_wrong_membership_fails(self, attack_dataset):
        with pytest.raises(ValueError, match="training-only"):
            duration_exposure.configure_duration_weights(
                self.dataset(attack_dataset), {"reserved"}
            )

    def test_yaml_forwards_enablement(self, tmp_path, monkeypatch):
        config = tmp_path / "duration.yaml"
        config.write_text("training:\n  duration_weighting: true\n")
        calls = []
        monkeypatch.setattr(sys, "argv", ["train", "--config", str(config)])
        monkeypatch.setattr(train_crnn, "run_training", lambda **kw: calls.append(kw))
        train_crnn.main()
        assert calls[0]["duration_weighting"] is True

    @pytest.mark.parametrize(
        "value,role,tails",
        [
            (1, "note_start", True),
            (True, "string_occupancy", True),
            (True, "note_start", False),
        ],
    )
    def test_invalid_entrypoint_policy_before_file_access(self, value, role, tails):
        with pytest.raises(ValueError, match="[Dd]uration"):
            train_crnn.run_training(
                h5_path="absent.h5",
                duration_weighting=value,
                auxiliary_role=role,
                cover_training_tails=tails,
            )
