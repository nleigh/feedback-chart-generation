"""Streaming, provenance-bound caches for declared inference heads."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
import json
from pathlib import Path
import re
from typing import Any

import h5py
import numpy as np

from src.ml.attack_inference import ATTACK_INFERENCE_VERSION
from src.models.crnn_contract import canonical_sha256, file_sha256

CACHE_VERSION = "declared-head-cache-v1"
MAX_FRAMES = 200_000
MAX_CACHE_BYTES = 2 * 1024**3


def _digest(value: Any) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _provenance(value: dict[str, Any]) -> dict[str, Any]:
    value = json.loads(json.dumps(value, allow_nan=False))
    required = {
        "version",
        "inference_version",
        "checkpoint_sha256",
        "corpus_sha256",
        "manifest_sha256",
        "declaration_sha256",
        "source_hashes_lf",
        "numerical_policy",
        "chunk_size",
        "overlap",
        "attack_enabled",
        "release_enabled",
        "records",
        "split",
        "qualified",
    }
    if not isinstance(value, dict) or set(value) != required:
        raise ValueError("Invalid cache provenance fields")
    if (
        value["version"] != CACHE_VERSION
        or value["inference_version"] != ATTACK_INFERENCE_VERSION
        or value["split"] != "val"
        or value["qualified"] is not False
        or any(not _digest(value[key]) for key in required if key.endswith("sha256"))
        or any(
            not isinstance(value[key], bool)
            for key in ("attack_enabled", "release_enabled")
        )
    ):
        raise ValueError("Invalid cache identity or head declarations")
    sources = value["source_hashes_lf"]
    if (
        not isinstance(sources, dict)
        or not sources
        or any(not key or not _digest(digest) for key, digest in sources.items())
    ):
        raise ValueError("Missing cache source bindings")
    policy = value["numerical_policy"]
    if (
        not isinstance(policy, dict)
        or set(policy)
        != {
            "float32_matmul_precision",
            "deterministic_algorithms",
            "cuda_matmul_allow_tf32",
            "cudnn_allow_tf32",
            "effective_precision",
        }
        or policy["float32_matmul_precision"] not in {"highest", "high", "medium"}
        or policy["effective_precision"] != "32-true"
        or any(
            not isinstance(policy[key], bool)
            for key in (
                "deterministic_algorithms",
                "cuda_matmul_allow_tf32",
                "cudnn_allow_tf32",
            )
        )
    ):
        raise ValueError("Invalid cache numerical policy")
    chunk, overlap = value["chunk_size"], value["overlap"]
    if (
        not isinstance(chunk, int)
        or isinstance(chunk, bool)
        or not isinstance(overlap, int)
        or isinstance(overlap, bool)
        or not 0 <= overlap < chunk
    ):
        raise ValueError("Invalid cache windows")
    records = value["records"]
    if not isinstance(records, dict) or not records:
        raise ValueError("Missing cache recording membership")
    total = 0
    for name, row in records.items():
        if (
            not re.fullmatch(r"[A-Za-z0-9_#-]+", name)
            or not isinstance(row, dict)
            or set(row) != {"frames", "features_sha256"}
            or not isinstance(row["frames"], int)
            or isinstance(row["frames"], bool)
            or not 0 < row["frames"] <= MAX_FRAMES
            or not _digest(row["features_sha256"])
        ):
            raise ValueError("Invalid cache recording declaration")
        total += (
            row["frames"] * sum(np.prod(shape) for shape in _shapes(value).values()) * 4
        )
    if total > MAX_CACHE_BYTES:
        raise ValueError("Declared cache exceeds memory-safe artifact limit")
    return value


def _shapes(provenance: dict[str, Any]) -> dict[str, tuple[int, ...]]:
    shapes = {"frets": (6, 20), "onsets": (6,)}
    if provenance["attack_enabled"]:
        shapes["attacks"] = (6, 20)
    if provenance["release_enabled"]:
        shapes["releases"] = (6,)
    return shapes


def _array(value: Any, shape: tuple[int, ...]) -> np.ndarray:
    if (
        not isinstance(value, np.ndarray)
        or value.shape != shape
        or value.dtype != np.dtype("float32")
        or not np.isfinite(value).all()
        or np.any(value < 0)
        or np.any(value > 1)
    ):
        raise ValueError("Invalid cached float32 probabilities")
    return value


def write_head_cache(
    path: Path,
    provenance: dict[str, Any],
    recordings: Iterator[tuple[str, Mapping[str, np.ndarray]]],
) -> str:
    """Write a fresh cache sequentially; retain incomplete files on failure.

    Provenance must come from independently admitted inputs. Return the final
    file hash only after all declared recordings have been supplied exactly once.
    """
    provenance = _provenance(provenance)
    shapes = _shapes(provenance)
    seen: set[str] = set()
    with h5py.File(path, "x") as cache:
        cache.attrs["provenance"] = json.dumps(
            provenance, sort_keys=True, allow_nan=False
        )
        cache.attrs["complete"] = False
        for name, heads in recordings:
            if (
                name not in provenance["records"]
                or name in seen
                or set(heads) != set(shapes)
            ):
                raise ValueError("Unexpected, duplicate or incomplete cache recording")
            frames = provenance["records"][name]["frames"]
            arrays = {
                key: _array(heads[key], (frames, *shape))
                for key, shape in shapes.items()
            }
            group = cache.create_group(name)
            for key, array in arrays.items():
                group.create_dataset(
                    key, data=array, compression="gzip", compression_opts=1
                )
            seen.add(name)
        if seen != set(provenance["records"]):
            raise ValueError("Missing declared cache recordings")
        cache.attrs["complete"] = True
    return file_sha256(path)


def _group(
    cache: h5py.File, name: str, provenance: dict[str, Any]
) -> dict[str, np.ndarray]:
    if not isinstance(cache.get(name, getlink=True), h5py.HardLink):
        raise ValueError("Cache recording must be local")
    group = cache[name]
    shapes = _shapes(provenance)
    if not isinstance(group, h5py.Group) or set(group) != set(shapes):
        raise ValueError("Cache head membership differs")
    result = {}
    for key, shape in shapes.items():
        if not isinstance(group.get(key, getlink=True), h5py.HardLink):
            raise ValueError("Cache head must be local")
        dataset = group[key]
        expected = (provenance["records"][name]["frames"], *shape)
        if (
            not isinstance(dataset, h5py.Dataset)
            or dataset.is_virtual
            or dataset.external
            or dataset.shape != expected
            or dataset.dtype != np.dtype("float32")
        ):
            raise ValueError("Invalid cache dataset storage or shape")
        result[key] = _array(dataset[:], expected)
    return result


class HeadCacheReader:
    """Read validated recording arrays while the owning context is open."""

    def __init__(self, cache: h5py.File, provenance: dict[str, Any]) -> None:
        self._cache = cache
        self._provenance = provenance

    def read(self, name: str) -> dict[str, np.ndarray]:
        """Return one declared recording, rejecting changes to its head arrays."""
        if name not in self._provenance["records"]:
            raise ValueError("Undeclared cache recording")
        return _group(self._cache, name, self._provenance)


@contextmanager
def open_head_cache(
    path: Path, expected_provenance: dict[str, Any], expected_sha256: str
) -> Iterator[HeadCacheReader]:
    """Validate every recording before use and recheck identity on successful exit.

    Consumers must not publish successful scoring until this context exits.
    Expected hashes and provenance must be obtained independently of the cache.
    Validation uses at most one recording's arrays at a time.
    """
    expected = _provenance(expected_provenance)
    if (
        not _digest(expected_sha256)
        or path.stat().st_size > MAX_CACHE_BYTES
        or file_sha256(path) != expected_sha256
    ):
        raise ValueError("Cache file identity differs")
    with h5py.File(path, "r") as cache:
        if (
            set(cache.attrs) != {"provenance", "complete"}
            or not isinstance(cache.attrs["complete"], (bool, np.bool_))
            or not bool(cache.attrs["complete"])
            or canonical_sha256(json.loads(cache.attrs["provenance"]))
            != canonical_sha256(expected)
            or set(cache) != set(expected["records"])
        ):
            raise ValueError("Cache completion, provenance or membership differs")
        for name in expected["records"]:
            _group(cache, name, expected)
        if file_sha256(path) != expected_sha256:
            raise ValueError("Cache changed during admission")
        yield HeadCacheReader(cache, expected)
    if file_sha256(path) != expected_sha256:
        raise ValueError("Cache changed during evaluation")
