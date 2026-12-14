"""Dataset duration maps use full references and joint pitch augmentation."""

from __future__ import annotations

import h5py
import pytest
import torch

from src.training.augmentation import CRNNDataset
from tests.training.test_attack_training import attack_dataset

__all__ = ["attack_dataset"]


class TestDurationDataset:
    """Keep weights aligned across windows, attacks and excluded recordings."""

    def test_full_map_sliced_with_labels_and_attack(self, attack_dataset, monkeypatch):
        original = h5py.Dataset.__getitem__

        def guarded(self, key):
            assert "reserved" not in self.name
            return original(self, key)

        monkeypatch.setattr(h5py.Dataset, "__getitem__", guarded)
        ds = CRNNDataset(
            str(attack_dataset),
            sequence_length=4,
            stride=4,
            dataset_names={"admitted"},
            auxiliary_role="note_start",
            augment=False,
            balance=False,
            include_attack_targets=True,
            cover_training_tails=True,
            duration_weights=[2, 1, 0.5],
        )
        assert len(ds) == 2
        for i in range(len(ds)):
            features, labels, onsets, attacks, weights = ds[i]
            assert weights.shape == labels.shape == attacks.shape
            assert torch.equal(weights > 0, labels > 0)
            assert torch.all(weights[labels > 0] == 2)
        assert (
            ds.duration_target_report["arrangements"]["admitted"]["positive_cells"] == 7
        )

    def test_joint_pitch_shift_preserves_weights(self, attack_dataset, monkeypatch):
        monkeypatch.setattr(
            "src.training.augmentation.random.randint", lambda low, high: 1
        )
        monkeypatch.setattr("src.training.augmentation.apply_spec_augment", lambda x: x)
        kwargs = dict(
            sequence_length=4,
            stride=4,
            dataset_names={"admitted"},
            auxiliary_role="note_start",
            balance=False,
            include_attack_targets=True,
            duration_weights=[2, 1, 0.5],
        )
        plain = CRNNDataset(str(attack_dataset), augment=False, **kwargs)[0]
        shifted = CRNNDataset(str(attack_dataset), augment=True, **kwargs)[0]
        for index in (1, 3, 4):
            torch.testing.assert_close(
                shifted[index][:, :, 1:], plain[index][:, :, :-1]
            )
            assert torch.count_nonzero(shifted[index][:, :, 0]) == 0

    def test_disabled_batch_unchanged(self, attack_dataset):
        ds = CRNNDataset(
            str(attack_dataset),
            sequence_length=4,
            stride=4,
            dataset_names={"admitted"},
            auxiliary_role="note_start",
            augment=False,
        )
        assert len(ds[0]) == 3
        assert ds._duration_targets == {}

    def test_unadmitted_role_rejected(self, attack_dataset):
        with pytest.raises(ValueError, match="admitted"):
            CRNNDataset(str(attack_dataset), duration_weights=[1, 1, 1])
