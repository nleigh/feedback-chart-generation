"""Full training-window coverage without padding or target misalignment."""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from src.training.augmentation import CRNNDataset
from src.training.label_generator import create_binary_targets


def make_corpus(path: Path, frames: int) -> Path:
    """Put one attack in the final frame with identifiable feature positions."""
    hop = 512 / 22050
    notes = [{"t": (frames - 1) * hop, "d": hop, "string": 2, "fret": 7}]
    with h5py.File(path, "w") as corpus:
        corpus.create_dataset(
            "features/song",
            data=np.repeat(-np.arange(frames, dtype=np.float32)[:, None], 168, 1),
        )
        labels = corpus.create_dataset(
            "labels/song", data=create_binary_targets(notes, frames, hop)
        )
        labels.attrs["reference_notes"] = json.dumps(notes)
    return path


def dataset(path: Path, **kwargs: object) -> CRNNDataset:
    """Use explicit membership with all optional target slices enabled."""
    options = dict(
        sequence_length=8,
        stride=4,
        augment=False,
        balance=False,
        dataset_names={"song"},
        auxiliary_role="note_start",
        include_attack_targets=True,
        include_release_targets=True,
        cover_training_tails=True,
    )
    options.update(kwargs)
    return CRNNDataset(str(path), **options)


class TestTrainingTailCoverage:
    """Exercise real indexing, targets, batching, and explicit refusals."""

    @pytest.mark.parametrize("frames", [8, 9, 12, 13, 16, 17, 29])
    @pytest.mark.parametrize("stride", [1, 4, 8])
    def test_complete_aligned_batches(self, tmp_path, frames, stride):
        ds = dataset(make_corpus(tmp_path / "corpus.h5", frames), stride=stride)
        intervals = [(start, end) for _, start, end in ds.indices]
        assert len(intervals) == len(set(intervals))
        assert set().union(*(set(range(a, b)) for a, b in intervals)) == set(
            range(frames)
        )
        assert all(b - a == 8 for a, b in intervals)
        features, occupancy, onsets, releases, attacks = ds[len(ds) - 1]
        assert torch.equal(features[:, 0], -torch.arange(frames - 8, frames).float())
        assert occupancy[-1, 2, 7] == attacks[-1, 2, 7] == onsets[-1, 2] == 1
        assert attacks[:-1].sum() == 0
        assert torch.equal(
            releases, torch.from_numpy(ds._release_targets["song"][-8:]).float()
        )
        for batch in DataLoader(ds, batch_size=3):
            assert all(tensor.shape[1] == 8 for tensor in batch)
        assert (
            ds.sampling_plan["training_window_policy"] == "full-windows-end-aligned-v1"
        )

    def test_disabled_policy_preserves_omitted_tail(self, tmp_path):
        ds = dataset(
            make_corpus(tmp_path / "corpus.h5", 13), cover_training_tails=False
        )
        assert ds.indices == [("song", 0, 8), ("song", 4, 12)]
        assert all(ds[index][-1].sum() == 0 for index in range(len(ds)))
        assert "training_window_policy" not in ds.sampling_plan

    @pytest.mark.parametrize("frames", [1, 7])
    def test_short_recording_refused(self, tmp_path, frames):
        with pytest.raises(ValueError, match="short recording"):
            dataset(make_corpus(tmp_path / "corpus.h5", frames))

    @pytest.mark.parametrize(
        "options",
        [{"stride": 9}, {"complete_coverage": True}, {"cover_training_tails": 1}],
    )
    def test_invalid_policy_refused_before_file_read(self, options):
        with pytest.raises(ValueError, match="coverage|boolean"):
            dataset(Path("missing.h5"), **options)
