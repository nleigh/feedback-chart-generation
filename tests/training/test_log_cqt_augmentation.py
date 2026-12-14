"""Log-CQT augmentation must suppress energy and retain fret alignment."""

from __future__ import annotations

import json
from unittest.mock import patch

import h5py
import numpy as np
import pytest
import torch

from src.audio.crnn_features import CQT_FLOOR_DB
from src.training.augmentation import CRNNDataset, apply_pitch_shift, apply_spec_augment
from src.training.run_manifest import RunManifest


class TestLogCQTNoiseFloor:
    """Padding and masking in decibels cannot inject maximum-amplitude bins."""

    @pytest.mark.parametrize("shift", [-2, 2])
    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    def test_shift_uses_floor_and_preserves_labels(self, shift, dtype):
        features = np.full((32, 168), -35, dtype=dtype)
        features[:, 40] = -5
        labels = np.zeros((32, 6, 20), dtype=np.int8)
        labels[10:15, 1, 5] = 1
        with patch("random.randint", return_value=shift):
            result, target = apply_pitch_shift(features, labels)
        padding = result[:, :4] if shift > 0 else result[:, -4:]
        assert np.all(padding == CQT_FLOOR_DB)
        assert np.all(result[:, 40 + shift * 2] == -5)
        assert target[:, 1, 5 + shift].sum() == labels.sum()
        assert result.dtype == dtype
        assert np.all(features[:, 40] == -5)
        assert np.all(features[:, :4] == -35)

    @pytest.mark.parametrize("time_mask,freq_mask", [(20, 0), (0, 10), (20, 10)])
    def test_mask_suppresses_instead_of_amplifies(self, time_mask, freq_mask):
        features = torch.full((64, 168), -35.0)
        with torch.random.fork_rng():
            torch.manual_seed(7)
            masked = apply_spec_augment(features, time_mask, freq_mask)
        changed = masked != features
        assert changed.any()
        assert torch.all(masked[changed] == CQT_FLOOR_DB)
        assert torch.all(masked <= features)
        assert torch.all(features == -35)

    def test_floor_only_input_stays_at_floor(self):
        features = np.full((64, 168), CQT_FLOOR_DB, dtype=np.float32)
        labels = np.zeros((64, 6, 20), dtype=np.int8)
        with patch("random.randint", return_value=3):
            shifted, target = apply_pitch_shift(features, labels)
        masked = apply_spec_augment(torch.from_numpy(shifted))
        assert torch.all(masked == CQT_FLOOR_DB)
        assert not target.any()

    def test_dataset_and_manifest_retain_enabled_policy(self, tmp_path):
        path = tmp_path / "data.h5"
        features = np.full((64, 168), -35, dtype=np.float32)
        labels = np.zeros((64, 6, 20), dtype=np.int8)
        with h5py.File(path, "w") as h5:
            h5.create_group("features").create_dataset("song", data=features)
            h5.create_group("labels").create_dataset("song", data=labels)
        training = CRNNDataset(
            str(path), sequence_length=64, augment=True, balance=False
        )
        validation = CRNNDataset(
            str(path), sequence_length=64, augment=False, balance=False
        )
        assert torch.equal(validation[0][0], torch.from_numpy(features))
        assert validation.augmentation_policy["enabled"] is False
        assert training.augmentation_policy["fill_db"] == -80
        manifest = RunManifest(
            run_id="fixture",
            dataset_path=str(path),
            dataset_sha256="fixture",
            splits={},
            split_hashes={},
            hyperparameters={
                "training_augmentation": training.augmentation_policy,
                "validation_augmentation": validation.augmentation_policy,
            },
        )
        output = tmp_path / "manifest.json"
        manifest.save_json(output)
        saved = json.loads(output.read_text())["hyperparameters"]
        assert saved["training_augmentation"]["enabled"] is True
        assert saved["validation_augmentation"]["enabled"] is False
        assert saved["training_augmentation"]["bins_per_semitone"] == 2
