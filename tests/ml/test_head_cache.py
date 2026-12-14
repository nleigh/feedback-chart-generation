"""Real-file admission and failure tests for declared head caches."""

from __future__ import annotations

from collections.abc import Iterator
from copy import deepcopy
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pytest

from src.ml import head_cache as cache_module
from src.ml.attack_inference import ATTACK_INFERENCE_VERSION
from src.ml.head_cache import CACHE_VERSION, open_head_cache, write_head_cache
from src.models.crnn_contract import file_sha256


def declaration(attack: bool = True, release: bool = True) -> dict[str, Any]:
    """Supply independently expected provenance for two synthetic recordings."""
    return {
        "version": CACHE_VERSION,
        "inference_version": ATTACK_INFERENCE_VERSION,
        "checkpoint_sha256": "a" * 64,
        "corpus_sha256": "b" * 64,
        "manifest_sha256": "c" * 64,
        "declaration_sha256": "d" * 64,
        "source_hashes_lf": {"src/ml/attack_inference.py": "e" * 64},
        "numerical_policy": {
            "float32_matmul_precision": "highest",
            "deterministic_algorithms": False,
            "cuda_matmul_allow_tf32": False,
            "cudnn_allow_tf32": True,
            "effective_precision": "32-true",
        },
        "chunk_size": 200,
        "overlap": 20,
        "attack_enabled": attack,
        "release_enabled": release,
        "records": {
            "first": {"frames": 3, "features_sha256": "f" * 64},
            "tail": {"frames": 1, "features_sha256": "0" * 64},
        },
        "split": "val",
        "qualified": False,
    }


def heads(
    frames: int, attack: bool = True, release: bool = True
) -> dict[str, np.ndarray]:
    """Create nonconstant probabilities with exact float32 endpoints."""
    shapes = {"frets": (frames, 6, 20), "onsets": (frames, 6)}
    if attack:
        shapes["attacks"] = (frames, 6, 20)
    if release:
        shapes["releases"] = (frames, 6)
    return {
        key: np.linspace(0, 1, int(np.prod(shape)), dtype=np.float32).reshape(shape)
        for key, shape in shapes.items()
    }


class TestHeadCache:
    """Exercise actual H5 round trips, incomplete writes and corrupt admission."""

    def test_sharp_pitch_recording_name(self, tmp_path: Path) -> None:
        expected = declaration()
        name = "04_Jazz2-187-F#_comp"
        expected["records"] = {name: expected["records"]["first"]}
        path = tmp_path / "sharp.h5"
        arrays = heads(3)
        digest = write_head_cache(path, expected, iter([(name, arrays)]))
        with open_head_cache(path, expected, digest) as reader:
            restored = reader.read(name)
        for key, array in arrays.items():
            np.testing.assert_array_equal(restored[key], array)

    @pytest.mark.parametrize(
        "attack,release", [(False, False), (True, False), (False, True), (True, True)]
    )
    def test_roundtrip(self, tmp_path: Path, attack: bool, release: bool) -> None:
        path = tmp_path / "heads.h5"
        expected = declaration(attack, release)
        rows = [
            ("first", heads(3, attack, release)),
            ("tail", heads(1, attack, release)),
        ]
        digest = write_head_cache(path, expected, iter(rows))
        with open_head_cache(path, expected, digest) as reader:
            for name, arrays in rows:
                restored = reader.read(name)
                assert set(restored) == set(arrays)
                for key in arrays:
                    np.testing.assert_array_equal(restored[key], arrays[key])
            with pytest.raises(ValueError, match="Undeclared"):
                reader.read("test")
        with pytest.raises((ValueError, KeyError)):
            reader.read("first")
        with pytest.raises(FileExistsError):
            write_head_cache(path, expected, iter(rows))
        assert file_sha256(path) == digest

    @pytest.mark.parametrize(
        "failure",
        ["missing", "duplicate", "extra", "missing_head", "extra_head", "producer"],
    )
    def test_failed_writer_is_not_admitted(self, tmp_path: Path, failure: str) -> None:
        path = tmp_path / "partial.h5"

        def records() -> Iterator[tuple[str, dict[str, np.ndarray]]]:
            yield "first", heads(3)
            if failure == "producer":
                raise RuntimeError("producer failed")
            if failure == "missing":
                return
            row = heads(1)
            if failure == "missing_head":
                del row["attacks"]
            if failure == "extra_head":
                row["unexpected"] = np.zeros(1, dtype=np.float32)
            yield {"duplicate": "first", "extra": "test"}.get(failure, "tail"), row

        with pytest.raises((ValueError, RuntimeError)):
            write_head_cache(path, declaration(), records())
        assert_invalid_cache(path)

    @pytest.mark.parametrize(
        "corruption",
        [
            "nan",
            "negative",
            "above_one",
            "float64",
            "shape",
            "missing_record",
            "extra_record",
            "missing_head",
            "soft_link",
            "external_link",
            "virtual",
            "external_storage",
        ],
    )
    def test_corrupt_storage_rejected(self, tmp_path: Path, corruption: str) -> None:
        path = tmp_path / "cache.h5"
        write_head_cache(
            path, declaration(), iter([("first", heads(3)), ("tail", heads(1))])
        )
        with h5py.File(path, "r+") as cache:
            if corruption in {"nan", "negative", "above_one"}:
                cache["tail/attacks"][0, 0, 0] = {
                    "nan": np.nan,
                    "negative": -0.1,
                    "above_one": 1.1,
                }[corruption]
            elif corruption == "missing_record":
                del cache["tail"]
            elif corruption == "extra_record":
                cache.create_group("test")
            else:
                del cache["tail/attacks"]
                group = cache["tail"]
                if corruption == "float64":
                    group.create_dataset(
                        "attacks", data=np.zeros((1, 6, 20), dtype=np.float64)
                    )
                elif corruption == "shape":
                    group.create_dataset(
                        "attacks", data=np.zeros((2, 6, 20), dtype=np.float32)
                    )
                elif corruption == "soft_link":
                    group["attacks"] = h5py.SoftLink("/tail/frets")
                elif corruption == "external_link":
                    group["attacks"] = h5py.ExternalLink("absent.h5", "/attacks")
                elif corruption == "virtual":
                    layout = h5py.VirtualLayout(shape=(1, 6, 20), dtype=np.float32)
                    layout[:] = h5py.VirtualSource(
                        "absent.h5", "attacks", shape=(1, 6, 20)
                    )
                    group.create_virtual_dataset("attacks", layout)
                elif corruption == "external_storage":
                    group.create_dataset(
                        "attacks",
                        shape=(1, 6, 20),
                        dtype=np.float32,
                        external=[("absent.raw", 0, h5py.h5f.UNLIMITED)],
                    )
        assert_invalid_cache(path)

    @pytest.mark.parametrize(
        "field,value",
        [
            ("split", "test"),
            ("qualified", True),
            ("attack_enabled", 1),
            ("checkpoint_sha256", "bad"),
            ("overlap", 200),
            ("chunk_size", True),
            ("source_hashes_lf", {}),
            ("numerical_policy", {}),
            ("records", {}),
        ],
    )
    def test_invalid_provenance_before_creation(
        self, tmp_path: Path, field: str, value: Any
    ) -> None:
        expected = declaration()
        expected[field] = value
        path = tmp_path / "cache.h5"
        with pytest.raises(ValueError):
            write_head_cache(path, expected, iter([]))
        assert not path.exists()

    def test_expected_identity_must_match(self, tmp_path: Path) -> None:
        path = tmp_path / "cache.h5"
        expected = declaration()
        digest = write_head_cache(
            path, expected, iter([("first", heads(3)), ("tail", heads(1))])
        )
        changed = deepcopy(expected)
        changed["checkpoint_sha256"] = "0" * 64
        for metadata, checksum in [(changed, digest), (expected, "0" * 64)]:
            with pytest.raises(ValueError):
                with open_head_cache(path, metadata, checksum):
                    pytest.fail("Mismatched identity admitted")

    def test_file_changed_on_exit_rejects_success(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        path = tmp_path / "cache.h5"
        expected = declaration()
        digest = write_head_cache(
            path, expected, iter([("first", heads(3)), ("tail", heads(1))])
        )
        calls = 0

        def changing_hash(target: Path) -> str:
            nonlocal calls
            calls += 1
            if calls == 3:
                with target.open("ab") as output:
                    output.write(b"changed after read")
            return file_sha256(target)

        monkeypatch.setattr(cache_module, "file_sha256", changing_hash)
        with pytest.raises(ValueError, match="changed during evaluation"):
            with open_head_cache(path, expected, digest) as reader:
                reader.read("first")
        assert calls == 3
        assert file_sha256(path) != digest

    @pytest.mark.parametrize("frames", [True, 0, -1, 200001])
    def test_unsafe_frame_count_before_creation(
        self, tmp_path: Path, frames: int
    ) -> None:
        expected = declaration()
        expected["records"]["first"]["frames"] = frames
        path = tmp_path / "cache.h5"
        with pytest.raises(ValueError):
            write_head_cache(path, expected, iter([]))
        assert not path.exists()

    def test_validation_checks_unrequested_record(self, tmp_path: Path) -> None:
        path = tmp_path / "cache.h5"
        expected = declaration()
        write_head_cache(
            path, expected, iter([("first", heads(3)), ("tail", heads(1))])
        )
        with h5py.File(path, "r+") as cache:
            cache["tail/onsets"][0, 0] = np.nan
        with pytest.raises(ValueError, match="probabilities"):
            with open_head_cache(path, expected, file_sha256(path)) as reader:
                reader.read("first")
                pytest.fail("Other recording was not validated before yielding")


def assert_invalid_cache(path: Path) -> None:
    """Reject malformed files even when their outer file hash is current."""
    with pytest.raises(ValueError):
        with open_head_cache(path, declaration(), file_sha256(path)):
            pytest.fail("Malformed cache admitted")
