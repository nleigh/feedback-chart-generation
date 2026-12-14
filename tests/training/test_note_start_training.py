"""Exercise annotation-derived targets through real dataset and trainer losses."""

from __future__ import annotations

import json
import math
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch
from torch import nn

from src.training.augmentation import CRNNDataset
from src.training.label_generator import create_binary_targets
from src.training import trainer as training


class TinyHeads(nn.Module):
    """Differentiable zero-logit heads for checking exact supervision losses."""

    def __init__(self, **kwargs: object) -> None:
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(()))

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch, _, frames = features.shape
        return self.bias.expand(batch, frames, 6), self.bias.expand(
            batch, frames, 6, 22
        )


@pytest.fixture
def recording(tmp_path: Path) -> Path:
    """Create aligned repeated-note labels and an excluded recording."""
    path = tmp_path / "corpus.h5"
    hop = 512 / 22050
    notes = [
        {"t": 0, "d": 6 * hop, "string": 0, "fret": 5},
        {"t": 2 * hop, "d": 4 * hop, "string": 0, "fret": 5},
        {"t": 8 * hop, "d": hop, "string": 1, "fret": 7},
    ]
    with h5py.File(path, "w") as corpus:
        for name in ("admitted", "reserved"):
            corpus.create_dataset(
                f"features/{name}", data=np.zeros((10, 168), dtype=np.float32)
            )
            labels = corpus.create_dataset(
                f"labels/{name}", data=create_binary_targets(notes, 10, hop)
            )
            if name == "admitted":
                labels.attrs["reference_notes"] = json.dumps(notes)
    return path


class TestNoteStartTraining:
    """Preserve event starts rather than substituting occupancy transitions."""

    def test_pitch_augmentation_preserves_start_alignment(
        self, recording: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr("src.training.augmentation.random.randint", lambda a, b: 1)
        dataset = CRNNDataset(
            str(recording),
            sequence_length=8,
            stride=8,
            augment=True,
            balance=False,
            dataset_names={"admitted"},
            auxiliary_role="note_start",
        )
        _, labels, onsets = dataset[0]
        assert labels[:, 0, 6].sum() == 6
        assert not labels[:, 0, 5].any()
        assert onsets.nonzero().tolist() == [[0, 0], [2, 0]]

    def test_balanced_selection_keeps_onsets_with_the_selected_window(
        self, tmp_path: Path
    ) -> None:
        path = tmp_path / "balanced.h5"
        hop = 512 / 22050
        notes = [
            {"t": frame * hop, "d": 2 * hop, "string": 0, "fret": 5} for frame in (0, 8)
        ]
        with h5py.File(path, "w") as corpus:
            corpus.create_dataset(
                "features/admitted",
                data=np.repeat(-np.arange(20, dtype=np.float32)[:, None], 168, axis=1),
            )
            labels = corpus.create_dataset(
                "labels/admitted", data=create_binary_targets(notes, 20, hop)
            )
            labels.attrs["reference_notes"] = json.dumps(notes)
        dataset = CRNNDataset(
            str(path),
            sequence_length=4,
            stride=4,
            augment=False,
            dataset_names={"admitted"},
            auxiliary_role="note_start",
        )
        seen = []
        for index in range(len(dataset)):
            features, labels, onsets = dataset[index]
            start = int(-features[0, 0])
            seen.append(start)
            assert int(onsets.sum()) == (1 if start in (0, 8) else 0)
            assert bool(labels.any()) == bool(onsets.any())
        assert set(seen) == {0, 4, 8, 12, 16}
        assert len(seen) == 6

    def test_repeated_notes_reach_the_actual_loss(
        self, recording: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        dataset = CRNNDataset(
            str(recording),
            sequence_length=8,
            stride=8,
            augment=False,
            balance=False,
            dataset_names={"admitted"},
            auxiliary_role="note_start",
        )
        batch = tuple(value.unsqueeze(0) for value in dataset[0])
        assert batch[1][0, :, 0, 5].sum().item() == 6
        assert batch[2][0, :, 0].nonzero().flatten().tolist() == [0, 2]
        monkeypatch.setattr(training, "GuitarTabCRNN", TinyHeads)
        module = training.CRNNLightningModule(
            compile_model=False,
            auxiliary_role="note_start",
            auxiliary_positive_weight=43,
            fret_loss_weight=0,
        )
        loss = module.training_step(batch, 0)
        assert loss.item() == pytest.approx(math.log(2) * (46 + 2 * 43) / 48)
        loss.backward()
        assert module.crnn.bias.grad is not None
        assert torch.isfinite(module.crnn.bias.grad)

    def test_full_validation_tail_and_boundary_sustain(self, recording: Path) -> None:
        dataset = CRNNDataset(
            str(recording),
            sequence_length=4,
            stride=4,
            augment=False,
            balance=False,
            complete_coverage=True,
            dataset_names={"admitted"},
            auxiliary_role="note_start",
        )
        assert len(dataset) == 3
        middle = dataset[1]
        assert middle[1][:, 0, 5].sum() == 2
        assert not middle[2].any()
        tail = dataset[2]
        assert tail[0].shape == (2, 168)
        assert tail[2].shape == (2, 6)
        assert tail[2].nonzero().tolist() == [[0, 1]]

    @pytest.mark.parametrize("fault", ["missing", "mismatch"])
    def test_annotation_admission(self, recording: Path, fault: str) -> None:
        with h5py.File(recording, "a") as corpus:
            if fault == "missing":
                del corpus["labels/admitted"].attrs["reference_notes"]
            else:
                corpus["labels/admitted"][:] = 0
        with pytest.raises(ValueError, match="Missing reference|Reference/occupancy"):
            CRNNDataset(
                str(recording), dataset_names={"admitted"}, auxiliary_role="note_start"
            )

    def test_missing_explicit_membership(self, recording: Path) -> None:
        with pytest.raises(ValueError, match="explicit dataset membership"):
            CRNNDataset(str(recording), auxiliary_role="note_start")

    def test_wrong_batch_and_checkpoint_role(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(training, "GuitarTabCRNN", TinyHeads)
        module = training.CRNNLightningModule(
            compile_model=False,
            auxiliary_role="note_start",
            auxiliary_positive_weight=43,
        )
        with pytest.raises(ValueError, match="Batch does not match"):
            module.training_step((torch.zeros(1, 8, 168), torch.zeros(1, 8, 6, 20)), 0)
        with pytest.raises(ValueError, match="does not match the trainer"):
            module.on_load_checkpoint({})
        checkpoint = {}
        module.on_save_checkpoint(checkpoint)
        assert checkpoint["auxiliary_role"] == "note_start"
        assert (
            checkpoint["auxiliary_target_contract"] == "canonical-note-start-frames-v1"
        )
        module.on_load_checkpoint(checkpoint)

    def test_auxiliary_metrics_are_not_named_occupancy(
        self, recording: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(training, "GuitarTabCRNN", TinyHeads)
        module = training.CRNNLightningModule(
            compile_model=False,
            auxiliary_role="note_start",
            auxiliary_positive_weight=43,
        )
        recorded = {}
        monkeypatch.setattr(
            module, "log", lambda key, value, **kwargs: recorded.update({key: value})
        )
        dataset = CRNNDataset(
            str(recording),
            sequence_length=8,
            stride=8,
            augment=False,
            balance=False,
            dataset_names={"admitted"},
            auxiliary_role="note_start",
        )
        module.on_validation_epoch_start()
        module.validation_step(tuple(value.unsqueeze(0) for value in dataset[0]), 0)
        module.on_validation_epoch_end()
        assert "val_f1_string_occupancy" not in recorded
        assert recorded["val_f1_note_start_frames"].item() == pytest.approx(4 / 50)
        assert recorded["val_f1_note_start_1frame"].item() == pytest.approx(4 / 50)
