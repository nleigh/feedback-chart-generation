from __future__ import annotations

from collections import Counter
from pathlib import Path
from unittest.mock import MagicMock, patch
import h5py
import pytest
import numpy as np
import torch
from src.training.augmentation import (
    is_active,
    apply_pitch_shift,
    apply_spec_augment,
    CRNNDataset,
)


def test_is_active():
    # Active
    labels_active = np.zeros((100, 6, 20))
    labels_active[50, 0, 5] = 1
    assert is_active(labels_active)

    # Silent
    labels_silent = np.zeros((100, 6, 20))
    assert not is_active(labels_silent)

    # Threshold
    labels_low = np.zeros((100, 6, 20))
    labels_low[50, 0, 5] = 0.4
    assert not is_active(labels_low, threshold=0.5)
    assert is_active(labels_low, threshold=0.3)


def test_apply_pitch_shift():
    # Features: (frames, bins) -> (100, 50)
    features = np.random.rand(100, 50).astype(np.float32)
    # Labels: (frames, strings, frets) -> (100, 6, 20)
    labels = np.zeros((100, 6, 20), dtype=np.float32)
    labels[50, 0, 5] = 1  # Fret 5

    # Shift up by 2 (allowed_min/max should be checked)
    # _get_fret_bounds returns (5, 5)
    # allowed_min = max(-4, -5) = -4
    # allowed_max = min(4, 19-5=14) = 4
    # Shift of 2 is valid.

    with patch("random.randint", return_value=2):
        shifted_features, shifted_labels = apply_pitch_shift(
            features, labels, max_shift=4
        )

    assert shifted_features.shape == features.shape
    assert shifted_labels.shape == labels.shape
    # Fret 5 should move to fret 7
    assert shifted_labels[50, 0, 7] == 1
    assert shifted_labels[50, 0, 5] == 0

    # Test zero shift
    feat_0, lab_0 = apply_pitch_shift(features, labels, max_shift=0)
    assert np.array_equal(feat_0, features)
    assert np.array_equal(lab_0, labels)


def test_apply_spec_augment():
    # Features: (frames, bins) -> (100, 50)
    features = torch.randn(100, 50)
    masked = apply_spec_augment(features, max_time_mask=10, max_freq_mask=5)

    assert masked.shape == features.shape
    assert masked.dtype == torch.float32


@patch("h5py.File")
def test_crnn_dataset_balancing(mock_h5_file):
    # Setup mock HDF5. CRNNDataset opens the file via a context manager
    # (`with h5py.File(...) as h5f`), so the entered object must be the
    # configured mock, and `__contains__`/`__exit__` behaviour must be
    # explicit (a bare MagicMock's `__contains__` returns False, which would
    # trip the `if "features" not in h5f: return` guard).
    mock_h5 = MagicMock()
    mock_h5_file.return_value = mock_h5
    mock_h5.__enter__.return_value = mock_h5
    mock_h5.__exit__.return_value = False
    mock_h5.__contains__.return_value = True

    # Dataset name "track1"
    # num_frames = 300, sequence_length = 200, stride = 100
    # start_indices: 0, 100
    # Slice 0: 0-200 (active). Slice 1: 100-300 (silent).

    labels_0 = np.zeros((200, 6, 20), dtype=np.float32)
    labels_0[50, 0, 5] = 1

    labels_1 = np.zeros((200, 6, 20), dtype=np.float32)

    labels_full = np.zeros((300, 6, 20), dtype=np.float32)
    labels_full[50, 0, 5] = 1

    # Map each requested frame slice to its label block. A callable keeps the
    # mock re-entrant so `__getitem__` can re-read the same windows.
    def _label_slice(key):
        if key == slice(None, None, None):
            return labels_full
        if key == slice(0, 200, None):
            return labels_0
        if key == slice(100, 300, None):
            return labels_1
        return np.zeros((200, 6, 20), dtype=np.float32)

    mock_labels_dataset = MagicMock()
    mock_labels_dataset.__getitem__.side_effect = _label_slice

    # Create a mock for the 'labels' group
    mock_labels_group = MagicMock()
    mock_labels_group.__getitem__.return_value = mock_labels_dataset

    # Create a mock for the 'features' group. Feature slices must be real
    # arrays because `__getitem__` converts them with `torch.from_numpy`.
    mock_features_dataset = MagicMock()
    mock_features_dataset.shape = (300, 50)
    mock_features_dataset.__getitem__.return_value = np.random.rand(200, 50).astype(
        np.float32
    )

    mock_features_group = MagicMock()
    mock_features_group.__getitem__.return_value = mock_features_dataset
    mock_features_group.keys.return_value = ["track1"]

    # Route root group access to the correct subgroup.
    mock_h5.__getitem__.side_effect = (
        lambda k: mock_features_group
        if k == "features"
        else mock_labels_group
        if k == "labels"
        else None
    )

    dataset = CRNNDataset(
        h5_path="dummy.h5",
        sequence_length=200,
        stride=100,
        balance=True,
        augment=False,
    )

    assert len(dataset.active_indices) == 1
    assert len(dataset.silent_indices) == 1
    assert len(dataset) == 2

    _, active_labels = dataset[0]
    assert np.any(active_labels.numpy() == 1)

    _, silent_labels = dataset[1]
    assert not np.any(silent_labels.numpy() == 1)

    _, repeat_labels = dataset[0]
    assert torch.equal(active_labels, repeat_labels)

    unbalanced = CRNNDataset(
        h5_path="dummy.h5",
        sequence_length=200,
        stride=100,
        balance=False,
        augment=False,
    )
    assert len(unbalanced) == 2
    _, first_labels = unbalanced[0]
    assert np.any(first_labels.numpy() == 1)


class TestBalancedWindowCoverage:
    """Read real indexed windows and verify every class remains represented."""

    def make_dataset(
        self, path: Path, active: int, silent: int, balance: bool = True
    ) -> CRNNDataset:
        """Write identifiable windows with a known activity-class distribution."""
        with h5py.File(path, "w") as handle:
            features, labels = (
                handle.create_group("features"),
                handle.create_group("labels"),
            )
            for index in range(active + silent):
                features.create_dataset(
                    str(index),
                    data=np.full((8, 168), -10 * (index + 1), dtype=np.float32),
                )
                target = np.zeros((8, 6, 20), dtype=np.int8)
                if index < active:
                    target[2:4, 0, 0] = 1
                labels.create_dataset(str(index), data=target)
        return CRNNDataset(
            str(path), sequence_length=8, stride=8, augment=False, balance=balance
        )

    @pytest.mark.parametrize(
        "active,silent",
        [(4, 1), (1, 4), (3, 2), (2, 3), (2, 2), (5, 0), (0, 5), (0, 0)],
    )
    def test_every_indexed_window_is_read(
        self, tmp_path: Path, active: int, silent: int
    ) -> None:
        dataset = self.make_dataset(tmp_path / "data.h5", active, silent)
        counts: Counter[int] = Counter()
        active_examples = 0
        for index in range(len(dataset)):
            features, labels = dataset[index]
            counts[int(-features[0, 0] / 10) - 1] += 1
            active_examples += int(labels.any())
        expected = 2 * max(active, silent) if active and silent else active + silent
        assert len(dataset) == expected <= 2 * len(dataset.indices)
        assert set(counts) == set(range(active + silent))
        plan = dataset.sampling_plan
        assert plan["full_epoch_examples"] == sum(counts.values())
        assert plan["full_epoch_unique_windows"] == len(counts)
        assert plan["full_epoch_active_examples"] == active_examples
        assert plan["full_epoch_silent_examples"] == expected - active_examples
        assert (
            plan["declared_recordings"] == plan["indexed_recordings"] == active + silent
        )
        if active and silent:
            assert active_examples == expected // 2
            majority = (
                range(active) if active >= silent else range(active, active + silent)
            )
            assert all(counts[i] == 1 for i in majority)
        else:
            assert all(value == 1 for value in counts.values())
            assert not plan["balance_applied"]

    def test_unbalanced_mode_still_visits_each_window_once(
        self, tmp_path: Path
    ) -> None:
        dataset = self.make_dataset(tmp_path / "data.h5", 4, 1, balance=False)
        values = [int(-dataset[i][0][0, 0] / 10) - 1 for i in range(len(dataset))]
        assert values == list(range(5))
        assert dataset.sampling_plan["mode"] == "all_indexed_once"

    def test_shuffle_seed_changes_order_without_changing_coverage(
        self, tmp_path: Path
    ) -> None:
        dataset = self.make_dataset(tmp_path / "data.h5", 4, 1)

        def epoch(seed: int) -> list[int]:
            loader = torch.utils.data.DataLoader(
                dataset,
                batch_size=1,
                shuffle=True,
                generator=torch.Generator().manual_seed(seed),
            )
            return [int(-features[0, 0, 0] / 10) - 1 for features, _ in loader]

        first, again, different = epoch(42), epoch(42), epoch(7)
        assert first == again
        assert first != different
        assert (
            Counter(first)
            == Counter(different)
            == Counter({0: 1, 1: 1, 2: 1, 3: 1, 4: 4})
        )

    def test_plan_exposes_declared_recordings_without_windows(
        self, tmp_path: Path
    ) -> None:
        path = tmp_path / "data.h5"
        self.make_dataset(path, 1, 1)
        with h5py.File(path, "a") as handle:
            handle["features"].create_dataset(
                "short", data=np.zeros((3, 168), dtype=np.float32)
            )
            handle["labels"].create_dataset(
                "short", data=np.zeros((3, 6, 20), dtype=np.int8)
            )
        dataset = CRNNDataset(
            str(path),
            sequence_length=8,
            stride=8,
            augment=False,
            dataset_names={"0", "short", "missing"},
        )
        plan = dataset.sampling_plan
        assert plan["declared_recordings"] == 3
        assert plan["indexed_recordings"] == 1
        assert plan["recordings_without_windows"] == ["missing", "short"]
        assert plan["indexed_recording_names"] == ["0"]
