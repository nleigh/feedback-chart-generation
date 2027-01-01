"""Reconcile CRNN windows consumed by completed steps against frozen splits."""

from __future__ import annotations

from collections import Counter
from hashlib import sha256
import json
from typing import Any

from torch.utils.data import Dataset

from src.training.augmentation import CRNNDataset


class TracedWindows(Dataset[dict[str, Any]]):
    """Carry sampler slot and interval through worker prefetch and collation."""

    def __init__(self, dataset: CRNNDataset, names: set[str]) -> None:
        self.dataset = dataset
        self.names = frozenset(names)
        if {entry[0] for entry in dataset.indices} != names:
            raise ValueError("CRNN indexed windows differ from the frozen split")

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> dict[str, Any]:
        window, samples = self.dataset.indexed_sample(index)
        return {
            "samples": samples,
            "window": json.dumps([index, *window], separators=(",", ":")),
        }


class WindowExposure:
    """Check one pass without retaining a list of every observation."""

    def __init__(self, windows: TracedWindows, limit: int | None = None) -> None:
        self.windows = windows
        self.expected = len(windows) if limit is None else min(limit, len(windows))
        self.seen = bytearray(len(windows))
        self.counts: Counter[str] = Counter()
        self.digest = sha256()

    def observe(self, batch: dict[str, Any]) -> None:
        """Count only batches that reached the model and completed a step."""
        if len(batch["window"]) != len(batch["samples"][0]):
            raise ValueError("Missing CRNN batch window identities")
        for token in batch["window"]:
            index, name, start, end = json.loads(token)
            if (
                not isinstance(index, int)
                or isinstance(index, bool)
                or not 0 <= index < len(self.seen)
                or self.seen[index]
                or name not in self.windows.names
                or (name, start, end) != self.windows.dataset.window_at(index)
                or end - start != batch["samples"][0].shape[1]
            ):
                raise ValueError("Duplicate or unexpected CRNN sampler window")
            self.seen[index] = 1
            self.counts[name] += 1
            self.digest.update(token.encode() + b"\n")

    def finish(self) -> dict[str, Any]:
        """Reject incomplete execution and report any smoke-test omissions."""
        missing = self.windows.names.difference(self.counts)
        if self.counts.total() != self.expected or (
            self.expected == len(self.seen) and missing
        ):
            raise ValueError("Incomplete CRNN sampler exposure")
        result = {
            "examples": self.expected,
            "sampler_size": len(self.seen),
            "examples_by_arrangement": dict(sorted(self.counts.items())),
            "unseen_arrangements": sorted(missing),
            "ordered_windows_sha256": self.digest.hexdigest(),
        }
        self.seen = bytearray(len(self.windows))
        self.counts.clear()
        self.digest = sha256()
        return result
