"""Recorded tiny-set admission cannot read held-out tensors or invent substitutes."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import pytest

from src.audio.crnn_features import FEATURE_VERSION
from src.training.evaluation_manifest import build_evaluation_manifest
from src.training.label_generator import create_binary_targets
from src.training import overfit_inputs as inputs


def corpus(root: Path) -> tuple[Path, Path, dict]:
    """Create four source-distinct synthetic arrangements for admission tests."""
    path = root / "corpus.h5"
    with h5py.File(path, "w") as h:
        features, labels = h.create_group("features"), h.create_group("labels")
        for index in range(4):
            name = f"arrangement_{index}"
            source = dict(
                version="crnn-source-v1",
                tuning={f"string{i}": 0 for i in range(6)},
                capo=0,
                cent_offset=0.0,
                source_sha256=str(index) * 64,
                recording_sha256=str(index) * 64,
                audio_sha256=str(index) * 64,
                annotation_sha256="a" * 64,
                feature_version=FEATURE_VERSION,
                instrument="lead",
                audio_role="isolated_guitar",
            )
            feature = features.create_dataset(
                name, data=np.full((20, 168), -index, dtype=np.float32)
            )
            feature.attrs["source_record"] = json.dumps(source)
            report = {}
            label = labels.create_dataset(
                name,
                data=create_binary_targets(
                    [dict(t=0.05, d=0.1, string=index, fret=3)],
                    20,
                    512 / 22050,
                    report=report,
                ),
            )
            label.attrs["label_report"] = json.dumps(report)
    manifest = build_evaluation_manifest(path)
    frozen = root / "manifest.json"
    frozen.write_text(json.dumps(manifest), encoding="utf-8")
    return path, frozen, manifest


class TestOverfitInputs:
    """Selection is fixed, bounded, verified and confined to the training split."""

    def test_training_only_and_tensor_identity(self, tmp_path, monkeypatch):
        path, frozen, manifest = corpus(tmp_path)
        heldout = set(manifest["splits"]["val"] + manifest["splits"]["test"])
        original = h5py.Dataset.__getitem__

        def read(dataset, key):
            assert dataset.name.rsplit("/", 1)[-1] not in heldout
            return original(dataset, key)

        monkeypatch.setattr(h5py.Dataset, "__getitem__", read)
        x, y, evidence = inputs.load_recorded_windows(path, frozen, sequence_length=11)
        assert x.shape == (2, 11, 168)
        assert y.shape == (2, 11, 6, 20)
        assert [w["arrangement"] for w in evidence["windows"]] == sorted(
            manifest["splits"]["train"]
        )
        assert (
            evidence["feature_tensor_sha256"] == hashlib.sha256(x.tobytes()).hexdigest()
        )
        assert (
            evidence["label_tensor_sha256"] == hashlib.sha256(y.tobytes()).hexdigest()
        )
        assert evidence["dataset_sha256"] == manifest["dataset_sha256"]
        assert evidence["quality_qualified"] is False

    def test_changed_original_cannot_change_admitted_snapshot(
        self, tmp_path, monkeypatch
    ):
        path, frozen, manifest = corpus(tmp_path)
        original = inputs._copy_bounded

        def snapshot(source, destination, limit):
            original(source, destination, limit)
            if source == path:
                path.write_bytes(b"changed after snapshot")

        monkeypatch.setattr(inputs, "_copy_bounded", snapshot)
        _, _, evidence = inputs.load_recorded_windows(path, frozen, sequence_length=11)
        assert evidence["dataset_sha256"] == manifest["dataset_sha256"]

    def test_changed_bytes_rejected_before_tensor_reads(self, tmp_path, monkeypatch):
        path, frozen, _ = corpus(tmp_path)
        with h5py.File(path, "r+") as h:
            h["features"]["arrangement_0"][0, 0] = -17
        monkeypatch.setattr(
            h5py.Dataset,
            "__getitem__",
            lambda *args: pytest.fail("No tensor reads before admission"),
        )
        with pytest.raises(ValueError, match="differs"):
            inputs.load_recorded_windows(path, frozen, sequence_length=11)

    @pytest.mark.parametrize(
        "options",
        [
            {"num_windows": True},
            {"num_windows": 9},
            {"num_windows": 0},
            {"sequence_length": 10},
            {"sequence_length": 513},
        ],
    )
    def test_bounds_reject_before_opening(self, options):
        with pytest.raises(ValueError, match="bounds"):
            inputs.load_recorded_windows(Path("missing"), Path("missing"), **options)

    @pytest.mark.parametrize(
        "options", [{"num_windows": 3, "sequence_length": 11}, {"sequence_length": 21}]
    )
    def test_no_padding_or_substitution(self, tmp_path, options):
        path, frozen, _ = corpus(tmp_path)
        with pytest.raises(ValueError):
            inputs.load_recorded_windows(path, frozen, **options)

    def test_snapshot_copy_is_bounded(self, tmp_path):
        source = tmp_path / "source"
        source.write_bytes(b"12345")
        with pytest.raises(ValueError, match="budget"):
            inputs._copy_bounded(source, tmp_path / "destination", 4)

    def test_silent_prefixes_fail_without_searching_other_windows(self, tmp_path):
        path, _, manifest = corpus(tmp_path)
        with h5py.File(path, "r+") as h:
            for name in manifest["splits"]["train"]:
                h["labels"][name][:11] = 0
        frozen = tmp_path / "updated.json"
        frozen.write_text(json.dumps(build_evaluation_manifest(path)))
        with pytest.raises(ValueError, match="no positive"):
            inputs.load_recorded_windows(path, frozen, sequence_length=11)
