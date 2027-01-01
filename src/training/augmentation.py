from __future__ import annotations

import json
import random

import h5py
import numpy as np
import torch
import torchaudio
from torch.utils.data import Dataset

from src.audio.crnn_features import BINS_PER_OCTAVE_CQT, CQT_FLOOR_DB, FEATURE_VERSION
from src.training.label_generator import NUM_FRETS, create_binary_targets
from src.training.duration_weighting import (
    DURATION_WEIGHT_VERSION,
    create_duration_weight_targets,
    validate_duration_weights,
)
from src.training.array_contract import (
    local_array,
    inspect_array_pair,
    paired_array_names,
)
from src.training.note_onset_targets import (
    NOTE_ONSET_CONTRACT_VERSION,
    create_note_onset_targets,
)

from src.training.note_release_targets import (
    NOTE_RELEASE_CONTRACT_VERSION,
    create_note_release_targets,
)
from src.training.note_attack_targets import (
    NOTE_ATTACK_CONTRACT_VERSION,
    create_note_attack_targets,
)

AUGMENTATION_VERSION = "log-cqt-floor-augmentation-v1"
VALIDATION_WINDOW_VERSION = "complete-unpadded-validation-windows-v1"
SAMPLING_VERSION = "complete-index-balanced-cycle-v1"
MAX_TIME_MASK_FRAMES = 20
MAX_FREQUENCY_MASK_BINS = 10
BINS_PER_SEMITONE = BINS_PER_OCTAVE_CQT // 12


def is_active(labels: np.ndarray, threshold: float = 0.5) -> bool:
    """Check if a window contains significant notes.

    Parameters
    ----------
    labels : np.ndarray
        Label matrix of shape (frames, strings, frets).
    threshold : float
        Probability threshold for a note to be considered active.

    Returns
    -------
    bool
        True if any note exceeds the threshold, False otherwise.
    """
    return np.any(labels > threshold)


def _get_fret_bounds(labels: np.ndarray) -> tuple[int, int]:
    """Find the minimum and maximum active fret in the label slice.

    Parameters
    ----------
    labels : np.ndarray
        Label matrix of shape (frames, strings, frets).

    Returns
    -------
    tuple[int, int]
        (min_fret, max_fret) present in the labels. If no notes are active,
        returns (NUM_FRETS, -1) so any shift is valid.
    """
    active_mask = labels > 0.5
    if not np.any(active_mask):
        return NUM_FRETS, -1

    active_frets = np.where(np.sum(active_mask, axis=(0, 1)) > 0)[0]
    return int(active_frets[0]), int(active_frets[-1])


def apply_pitch_shift(
    features: np.ndarray, labels: np.ndarray, max_shift: int = 4
) -> tuple[np.ndarray, np.ndarray]:
    """Apply a random pitch shift to CQT features and label matrices.

    Parameters
    ----------
    features : np.ndarray
        CQT features of shape (frames, bins).
    labels : np.ndarray
        Label matrix of shape (frames, strings, frets).
    max_shift : int
        Maximum semitones to shift up or down.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        The shifted features and labels.
    """
    if max_shift == 0:
        return features, labels

    min_fret, max_fret = _get_fret_bounds(labels)

    lowest_allowed_shift = -min_fret
    highest_allowed_shift = (NUM_FRETS - 1) - max_fret

    allowed_min = max(-max_shift, lowest_allowed_shift)
    allowed_max = min(max_shift, highest_allowed_shift)

    if allowed_min > allowed_max:
        return features, labels

    shift = random.randint(allowed_min, allowed_max)
    if shift == 0:
        return features, labels

    shifted_features = np.full_like(features, CQT_FLOOR_DB)
    shifted_labels = np.zeros_like(labels)

    bin_shift = shift * BINS_PER_SEMITONE

    if bin_shift > 0:
        shifted_features[:, bin_shift:] = features[:, :-bin_shift]
    else:
        shifted_features[:, :bin_shift] = features[:, -bin_shift:]

    if shift > 0:
        shifted_labels[:, :, shift:] = labels[:, :, :-shift]
    else:
        shifted_labels[:, :, :shift] = labels[:, :, -shift:]

    return shifted_features, shifted_labels


def apply_spec_augment(
    features: torch.Tensor,
    max_time_mask: int = MAX_TIME_MASK_FRAMES,
    max_freq_mask: int = MAX_FREQUENCY_MASK_BINS,
) -> torch.Tensor:
    """Apply random SpecAugment masking to the features.

    Parameters
    ----------
    features : torch.Tensor
        Features of shape (frames, bins).
    max_time_mask : int
        Maximum number of consecutive frames to mask.
    max_freq_mask : int
        Maximum number of consecutive frequency bins to mask.

    Returns
    -------
    torch.Tensor
        Masked features.
    """
    x = features.T.unsqueeze(0)  # Shape: (1, bins, frames)

    time_mask = torchaudio.transforms.TimeMasking(time_mask_param=max_time_mask)
    freq_mask = torchaudio.transforms.FrequencyMasking(freq_mask_param=max_freq_mask)

    x = time_mask(x, mask_value=CQT_FLOOR_DB)
    x = freq_mask(x, mask_value=CQT_FLOOR_DB)

    return x.squeeze(0).T


class CRNNDataset(Dataset):
    """PyTorch Dataset for reading packaged HDF5 tablature features.

    Reads pre-computed CQT features and label matrices, applying dynamic
    pitch shifting and SpecAugment during training.

    When ``balance`` is True, even indices yield active windows and odd
    indices yield silent windows when both classes exist. Each full epoch
    includes every indexed window, cycling the smaller class to yield equal
    active/silent window counts. This does not balance individual note frames.
    The epoch length is ``2 * max(active, silent)``, at most twice the index.
    Unbalanced or single-class datasets yield every window once in scan order.
    """

    def __init__(
        self,
        h5_path: str,
        sequence_length: int = 200,
        stride: int = 100,
        augment: bool = True,
        max_pitch_shift: int = 4,
        dataset_names: set[str] | None = None,
        balance: bool = True,
        complete_coverage: bool = False,
        auxiliary_role: str = "string_occupancy",
        include_release_targets: bool = False,
        include_attack_targets: bool = False,
        cover_training_tails: bool = False,
        duration_weights: list[float] | None = None,
    ) -> None:
        super().__init__()
        for value in (sequence_length, stride):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError("Window length and stride must be positive integers")
        if not isinstance(complete_coverage, bool):
            raise ValueError("complete_coverage must be a boolean")
        if not isinstance(cover_training_tails, bool):
            raise ValueError("cover_training_tails must be a boolean")
        if cover_training_tails and (complete_coverage or stride > sequence_length):
            raise ValueError(
                "Training tail coverage requires training mode and stride at most window length"
            )
        self.cover_training_tails = cover_training_tails
        if complete_coverage and (augment or balance or stride != sequence_length):
            raise ValueError(
                "Complete validation requires no augmentation/balancing and stride equal to window length"
            )
        if auxiliary_role not in ("string_occupancy", "note_start"):
            raise ValueError("Unsupported auxiliary role")
        if auxiliary_role == "note_start" and not dataset_names:
            raise ValueError(
                "Note-start supervision requires explicit dataset membership"
            )
        if not isinstance(include_release_targets, bool):
            raise ValueError("include_release_targets must be a boolean")
        if include_release_targets and auxiliary_role != "note_start":
            raise ValueError("Release supervision requires note-start supervision")
        self.include_release_targets = include_release_targets
        if not isinstance(include_attack_targets, bool):
            raise ValueError("include_attack_targets must be a boolean")
        if include_attack_targets and auxiliary_role != "note_start":
            raise ValueError("Attack supervision requires note-start supervision")
        self.duration_weights = (
            validate_duration_weights(duration_weights)
            if duration_weights is not None
            else None
        )
        if self.duration_weights is not None and auxiliary_role != "note_start":
            raise ValueError(
                "Duration weighting requires admitted note-start references"
            )
        self._duration_targets: dict[str, np.ndarray] = {}
        self.duration_target_report: dict = {
            "contract_version": DURATION_WEIGHT_VERSION
            if self.duration_weights is not None
            else None,
            "weights": list(self.duration_weights)
            if self.duration_weights is not None
            else None,
            "arrangements": {},
        }
        self.include_attack_targets = include_attack_targets
        self._attack_targets: dict[str, np.ndarray] = {}
        self.attack_target_report: dict = {
            "contract_version": NOTE_ATTACK_CONTRACT_VERSION,
            "enabled": include_attack_targets,
            "arrangements": {},
        }
        self._release_targets: dict[str, np.ndarray] = {}
        self.release_target_report: dict = {
            "contract_version": NOTE_RELEASE_CONTRACT_VERSION,
            "enabled": include_release_targets,
            "arrangements": {},
        }
        self.auxiliary_role = auxiliary_role
        self._onset_targets: dict[str, np.ndarray] = {}
        self.onset_target_report: dict = {
            "role": auxiliary_role,
            "contract_version": NOTE_ONSET_CONTRACT_VERSION
            if auxiliary_role == "note_start"
            else None,
            "arrangements": {},
        }
        self.h5_path = h5_path
        self.sequence_length = sequence_length
        self.stride = stride
        self.augment = augment
        self.max_pitch_shift = max_pitch_shift
        self.dataset_names = dataset_names
        self.balance = balance
        self.complete_coverage = complete_coverage
        self.coverage_report: dict = {
            "version": VALIDATION_WINDOW_VERSION,
            "complete_coverage": complete_coverage,
            "arrangements": {},
        }
        self.augmentation_policy = {
            "version": AUGMENTATION_VERSION,
            "feature_version": FEATURE_VERSION,
            "enabled": augment,
            "max_pitch_shift_semitones": max_pitch_shift,
            "bins_per_semitone": BINS_PER_SEMITONE,
            "fill_db": CQT_FLOOR_DB,
            "max_time_mask_frames": MAX_TIME_MASK_FRAMES,
            "max_frequency_mask_bins": MAX_FREQUENCY_MASK_BINS,
            "attack_fret_alignment": "joint-occupancy-attack-shift-bounds-v1"
            if include_attack_targets
            else None,
        }

        if self.duration_weights is not None:
            self.augmentation_policy["duration_fret_alignment"] = (
                "joint-occupancy-duration-shift-v1"
            )

        self.active_indices: list[tuple[str, int, int]] = []
        self.silent_indices: list[tuple[str, int, int]] = []
        self.indices: list[tuple[str, int, int]] = []
        self._selected_recordings: set[str] = set()
        self._build_index()

    def _build_index(self) -> None:
        """Scan the HDF5 file and build indices for active and silent windows."""
        with h5py.File(self.h5_path, "r") as h5f:
            if self.auxiliary_role == "note_start":
                paired_array_names(h5f)
            if "features" not in h5f:
                if self.complete_coverage:
                    raise ValueError("Validation features are missing")
                return
            if self.complete_coverage and self.dataset_names is not None:
                missing = self.dataset_names - set(h5f["features"].keys())
                if missing:
                    raise ValueError(
                        f"Validation arrangements are missing: {sorted(missing)}"
                    )

            if self.auxiliary_role == "note_start":
                missing = self.dataset_names - set(h5f["features"].keys())
                if missing:
                    raise ValueError(
                        f"Note-start arrangements are missing: {sorted(missing)}"
                    )
            for dataset_name in h5f["features"].keys():
                if (
                    self.dataset_names is not None
                    and dataset_name not in self.dataset_names
                ):
                    continue
                self._selected_recordings.add(dataset_name)
                num_frames = h5f["features"][dataset_name].shape[0]
                if self.auxiliary_role == "note_start":
                    features = local_array(h5f["features"], dataset_name)
                    labels = local_array(h5f["labels"], dataset_name)
                    if inspect_array_pair(features, labels, metadata_only=True)[
                        "errors"
                    ]:
                        raise ValueError(
                            f"Invalid note-start array schema: {dataset_name}"
                        )
                    if num_frames > 200_000:
                        raise ValueError("Note-start recording exceeds the frame bound")
                    if "reference_notes" not in labels.attrs:
                        raise ValueError(f"Missing reference notes: {dataset_name}")
                    raw_notes = labels.attrs["reference_notes"]
                    if len(raw_notes) > 16 * 1024**2:
                        raise ValueError("Reference annotations exceed the size bound")
                    notes = json.loads(raw_notes)
                    if not isinstance(notes, list):
                        raise ValueError("Reference notes must be a list")
                    if not np.array_equal(
                        create_binary_targets(notes, num_frames, 512 / 22050), labels[:]
                    ):
                        raise ValueError(
                            f"Reference/occupancy mismatch: {dataset_name}"
                        )
                    report = {}
                    if self.duration_weights is not None:
                        duration_targets = create_duration_weight_targets(
                            notes, num_frames, 512 / 22050, self.duration_weights
                        )
                        if not np.array_equal(duration_targets > 0, labels[:] > 0):
                            raise ValueError(
                                "Duration weights differ from occupancy targets"
                            )
                        self._duration_targets[dataset_name] = duration_targets
                        self.duration_target_report["arrangements"][dataset_name] = {
                            "frames": num_frames,
                            "positive_cells": int(np.count_nonzero(duration_targets)),
                            "positive_weight_mass": float(
                                duration_targets.sum(dtype=np.float64)
                            ),
                        }
                    targets = create_note_onset_targets(
                        notes, num_frames, 512 / 22050, report=report
                    )
                    if report["excluded_events"]:
                        raise ValueError(
                            f"Unadmitted note-start events: {dataset_name}"
                        )
                    if self.include_release_targets:
                        release_report = {}
                        self._release_targets[dataset_name] = (
                            create_note_release_targets(
                                notes, num_frames, 512 / 22050, report=release_report
                            )
                        )
                        self.release_target_report["arrangements"][dataset_name] = (
                            release_report
                        )
                    self._onset_targets[dataset_name] = targets
                    self.onset_target_report["arrangements"][dataset_name] = report
                    if self.include_attack_targets:
                        attack_report = {}
                        self._attack_targets[dataset_name] = create_note_attack_targets(
                            notes, num_frames, 512 / 22050, report=attack_report
                        )
                        if attack_report["excluded_events"]:
                            raise ValueError(
                                f"Unadmitted attack events: {dataset_name}"
                            )
                        attack_report.pop("events")
                        attack_report["total_cells"] = int(
                            self._attack_targets[dataset_name].size
                        )
                        self.attack_target_report["arrangements"][dataset_name] = (
                            attack_report
                        )

                if self.complete_coverage:
                    if (
                        num_frames <= 0
                        or h5f["features"][dataset_name].shape != (num_frames, 168)
                        or h5f["labels"][dataset_name].shape != (num_frames, 6, 20)
                    ):
                        raise ValueError(
                            f"Invalid aligned validation arrays: {dataset_name}"
                        )
                if num_frames < self.sequence_length and not self.complete_coverage:
                    if self.cover_training_tails:
                        raise ValueError(
                            f"Training tail coverage cannot batch short recording: {dataset_name}"
                        )
                    continue

                labels_all = (
                    h5f["labels"][dataset_name]
                    if self.complete_coverage
                    else h5f["labels"][dataset_name][:]
                )

                stop = (
                    num_frames
                    if self.complete_coverage
                    else num_frames - self.sequence_length + 1
                )
                starts = list(range(0, stop, self.stride))
                if self.cover_training_tails:
                    final_start = num_frames - self.sequence_length
                    if starts[-1] != final_start:
                        starts.append(final_start)
                covered_frames = 0
                for start_idx in starts:
                    end_idx = min(start_idx + self.sequence_length, num_frames)
                    covered_frames += end_idx - start_idx

                    labels = labels_all[start_idx:end_idx]
                    entry = (dataset_name, start_idx, end_idx)
                    self.indices.append(entry)

                    if is_active(labels):
                        self.active_indices.append(entry)
                    else:
                        self.silent_indices.append(entry)
                if self.complete_coverage:
                    self.coverage_report["arrangements"][dataset_name] = {
                        "source_frames": num_frames,
                        "covered_frames": covered_frames,
                        "windows": len(starts),
                        "final_window_frames": num_frames - starts[-1],
                    }
            if self.complete_coverage and not self.indices:
                raise ValueError("Complete validation selection is empty")

    @property
    def sampling_plan(self) -> dict:
        """Describe a complete sampler epoch, not samples observed by a trainer."""
        active, silent = len(self.active_indices), len(self.silent_indices)
        balanced = bool(self.balance and active and silent)
        declared = sorted(
            self.dataset_names
            if self.dataset_names is not None
            else self._selected_recordings
        )
        indexed = sorted({entry[0] for entry in self.indices})
        plan = {
            "version": SAMPLING_VERSION,
            "scope": "full_epoch_plan_not_observed_execution",
            "mode": "balanced_cycle" if balanced else "all_indexed_once",
            "balance_requested": self.balance,
            "balance_applied": balanced,
            "sequence_length": self.sequence_length,
            "stride": self.stride,
            "declared_recordings": len(declared),
            "declared_recording_names": declared,
            "indexed_recordings": len(indexed),
            "indexed_recording_names": indexed,
            "recordings_without_windows": sorted(set(declared) - set(indexed)),
            "indexed_windows": len(self.indices),
            "indexed_active_windows": active,
            "indexed_silent_windows": silent,
            "full_epoch_examples": len(self),
            "full_epoch_unique_windows": len(self.indices),
            "full_epoch_active_examples": max(active, silent) if balanced else active,
            "full_epoch_silent_examples": max(active, silent) if balanced else silent,
            "ordering": "Alternating active/silent with minority cycling"
            if balanced
            else "Index scan order",
        }
        if self.cover_training_tails:
            plan["training_window_policy"] = "full-windows-end-aligned-v1"
            plan["short_recording_policy"] = "reject"
        return plan

    def __len__(self) -> int:
        if self.balance and self.active_indices and self.silent_indices:
            return 2 * max(len(self.active_indices), len(self.silent_indices))
        return len(self.indices)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, ...]:
        return self.indexed_sample(idx)[1]

    def indexed_sample(
        self, idx: int
    ) -> tuple[tuple[str, int, int], tuple[torch.Tensor, ...]]:
        """Return the resolved recording interval with the tensors read from it."""
        window = self.window_at(idx)
        return window, self._read_window(*window)

    def window_at(self, idx: int) -> tuple[str, int, int]:
        """Resolve a sampler slot, including repeated minority windows."""
        if not self.indices:
            raise IndexError("CRNNDataset index is empty")
        if self.complete_coverage and not 0 <= idx < len(self.indices):
            raise IndexError("Validation window index is out of range")
        if self.balance and self.active_indices and self.silent_indices:
            half = idx // 2
            if idx % 2 == 0:
                dataset_name, start_idx, end_idx = self.active_indices[
                    half % len(self.active_indices)
                ]
            else:
                dataset_name, start_idx, end_idx = self.silent_indices[
                    half % len(self.silent_indices)
                ]
        else:
            dataset_name, start_idx, end_idx = self.indices[idx % len(self.indices)]

        return dataset_name, start_idx, end_idx

    def _read_window(
        self, dataset_name: str, start_idx: int, end_idx: int
    ) -> tuple[torch.Tensor, ...]:
        """Load and transform one resolved recording interval."""
        with h5py.File(self.h5_path, "r") as h5f:
            features = h5f["features"][dataset_name][start_idx:end_idx]
            labels = h5f["labels"][dataset_name][start_idx:end_idx]

        attack_targets = (
            self._attack_targets[dataset_name][start_idx:end_idx].copy()
            if self.include_attack_targets
            else None
        )
        duration_targets = (
            self._duration_targets[dataset_name][start_idx:end_idx].copy()
            if self.duration_weights is not None
            else None
        )
        if self.augment and (
            self.include_attack_targets or duration_targets is not None
        ):
            parts = [labels]
            if attack_targets is not None:
                parts.append(attack_targets)
            if duration_targets is not None:
                parts.append(duration_targets)
            features, joint = apply_pitch_shift(
                features, np.concatenate(parts, axis=1), self.max_pitch_shift
            )
            labels = joint[:, :6]
            offset = 6
            if attack_targets is not None:
                attack_targets = joint[:, offset : offset + 6]
                offset += 6
            if duration_targets is not None:
                duration_targets = joint[:, offset : offset + 6]
        elif self.augment:
            features, labels = apply_pitch_shift(features, labels, self.max_pitch_shift)

        features_tensor = torch.from_numpy(features).float()
        labels_tensor = torch.from_numpy(labels).float()

        if self.augment:
            features_tensor = apply_spec_augment(features_tensor)

        if self.auxiliary_role == "note_start":
            onset_tensor = torch.from_numpy(
                self._onset_targets[dataset_name][start_idx:end_idx].copy()
            ).float()
            output = (features_tensor, labels_tensor, onset_tensor)
            if self.include_release_targets:
                release_tensor = torch.from_numpy(
                    self._release_targets[dataset_name][start_idx:end_idx].copy()
                ).float()
                output += (release_tensor,)
            if self.include_attack_targets:
                output += (torch.from_numpy(attack_targets.copy()).float(),)
            if duration_targets is not None:
                output += (torch.from_numpy(duration_targets.copy()).float(),)
            return output
        return features_tensor, labels_tensor
