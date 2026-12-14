"""Full-recording release supervision through dataset windows."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch
import h5py
import numpy as np
import pytest
import torch
from src.training.augmentation import CRNNDataset
from src.training.label_generator import create_binary_targets


class TestReleaseDataset:
    def make_dataset(self, path: Path, **kwargs) -> CRNNDataset:
        """Build adjacent notes, a crossing note and a silent final window."""
        hop = 512 / 22050
        notes = [
            {"t": 0, "d": 2 * hop, "string": 0, "fret": 5},
            {"t": 2 * hop, "d": 4 * hop, "string": 0, "fret": 5},
        ]
        with h5py.File(path, "w") as h:
            h.create_group("features").create_dataset(
                "song", data=np.zeros((12, 168), dtype=np.float32)
            )
            labels = h.create_group("labels").create_dataset(
                "song", data=create_binary_targets(notes, 12, hop)
            )
            labels.attrs["reference_notes"] = json.dumps(notes)
        return CRNNDataset(
            str(path),
            sequence_length=4,
            stride=4,
            augment=False,
            balance=False,
            dataset_names={"song"},
            auxiliary_role="note_start",
            **kwargs,
        )

    def test_slices_keep_real_releases_and_silence(self, tmp_path: Path) -> None:
        dataset = self.make_dataset(tmp_path / "data.h5", include_release_targets=True)
        assert len(dataset) == 3
        assert torch.nonzero(dataset[0][3]).tolist() == [[2, 0]]
        assert torch.nonzero(dataset[1][3]).tolist() == [[2, 0]]
        assert not dataset[2][3].any()
        assert not dataset[1][2].any()
        assert (
            dataset.release_target_report["arrangements"]["song"]["positive_cells"] == 2
        )
        dataset[0][3].fill_(1)
        assert dataset[0][3].sum() == 1

    def test_pitch_augmentation_preserves_release_times(self, tmp_path: Path) -> None:
        dataset = self.make_dataset(tmp_path / "data.h5", include_release_targets=True)
        expected = dataset[0]
        dataset.augment = True
        with patch("src.training.augmentation.random.randint", return_value=1), patch(
            "src.training.augmentation.apply_spec_augment", side_effect=lambda x: x
        ):
            actual = dataset[0]
        assert torch.equal(actual[3], expected[3])
        assert torch.equal(actual[2], expected[2])
        assert actual[1][:, 0, 6].sum() == expected[1][:, 0, 5].sum()

    def test_default_keeps_three_item_batch(self, tmp_path: Path) -> None:
        dataset = self.make_dataset(tmp_path / "data.h5")
        assert len(dataset[0]) == 3
        assert not dataset.release_target_report["enabled"]

    @pytest.mark.parametrize(
        "kwargs", [{"include_release_targets": True}, {"include_release_targets": 1}]
    )
    def test_invalid_mode_rejected_before_open(self, kwargs: dict) -> None:
        with pytest.raises(ValueError):
            CRNNDataset("missing.h5", **kwargs)
