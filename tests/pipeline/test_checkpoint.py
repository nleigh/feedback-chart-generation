from __future__ import annotations

import os
from tempfile import TemporaryDirectory

import pytest

from src.pipeline.checkpoint import (
    append_processed_hash,
    batched,
    read_processed_hashes,
)


def test_checkpoint_io():
    """Verify that hashes can be successfully appended and read back."""
    with TemporaryDirectory() as temp_dir:
        log_file = os.path.join(temp_dir, "processed_hashes.txt")

        # Reading a non-existent file should return an empty set
        initial_hashes = read_processed_hashes(log_file)
        assert initial_hashes == set()

        # Append some mock MD5 hashes
        append_processed_hash(log_file, "d41d8cd98f00b204e9800998ecf8427e")
        append_processed_hash(log_file, "0cc175b9c0f1b6a831c399e269772661")

        # Read back
        updated_hashes = read_processed_hashes(log_file)
        assert len(updated_hashes) == 2
        assert "d41d8cd98f00b204e9800998ecf8427e" in updated_hashes
        assert "0cc175b9c0f1b6a831c399e269772661" in updated_hashes


def test_append_creates_parent_directories():
    """Verify that append_processed_hash creates missing parent directories."""
    with TemporaryDirectory() as temp_dir:
        log_file = os.path.join(temp_dir, "nested", "deep", "processed_hashes.txt")
        append_processed_hash(log_file, "d41d8cd98f00b204e9800998ecf8427e")
        hashes = read_processed_hashes(log_file)
        assert "d41d8cd98f00b204e9800998ecf8427e" in hashes


def test_batched_generator():
    """Verify the batched generator correctly chunks iterables."""
    items = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]

    # Batch size 3 -> [1,2,3], [4,5,6], [7,8,9], [10]
    batches = list(batched(items, 3))
    assert len(batches) == 4
    assert batches[0] == [1, 2, 3]
    assert batches[1] == [4, 5, 6]
    assert batches[2] == [7, 8, 9]
    assert batches[3] == [10]

    # Batch size larger than iterable
    batches_large = list(batched(items, 50))
    assert len(batches_large) == 1
    assert batches_large[0] == items

    # Empty iterable
    batches_empty = list(batched([], 50))
    assert len(batches_empty) == 0


def test_batched_raises_for_invalid_n():
    """Verify that batched() raises ValueError when n < 1."""
    with pytest.raises(ValueError, match="n must be at least one"):
        list(batched([1, 2, 3], 0))
