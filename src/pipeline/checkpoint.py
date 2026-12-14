from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Iterable, Iterator, List, TypeVar

T = TypeVar("T")


def _init_db(log_file: str) -> None:
    Path(log_file).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(log_file)
    try:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS processed_hashes (
                md5_hash TEXT PRIMARY KEY,
                processed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        conn.commit()
    finally:
        conn.close()


def read_processed_hashes(log_file: str) -> set[str]:
    """
    Reads MD5 hashes from a SQLite database checkpoint.

    Args:
        log_file: Path to the SQLite database file (e.g. inventory.db).

    Returns:
        A set of MD5 hash strings.
    """
    _init_db(log_file)
    conn = sqlite3.connect(log_file)
    try:
        cursor = conn.execute("SELECT md5_hash FROM processed_hashes")
        return {row[0] for row in cursor.fetchall()}
    finally:
        conn.close()


def append_processed_hash(log_file: str, md5_hash: str) -> None:
    """
    Appends an MD5 hash to the SQLite database checkpoint.

    Args:
        log_file: Path to the SQLite database file.
        md5_hash: The MD5 hash string to append.
    """
    _init_db(log_file)
    conn = sqlite3.connect(log_file)
    try:
        conn.execute(
            "INSERT OR IGNORE INTO processed_hashes (md5_hash) VALUES (?)", (md5_hash,)
        )
        conn.commit()
    finally:
        conn.close()


def batched(iterable: Iterable[T], n: int) -> Iterator[List[T]]:
    """
    Chunks an iterable into batches of size n.

    Provides functionality similar to itertools.batched (Python 3.12+),
    but compatible with older Python versions.

    Args:
        iterable: The iterable to chunk.
        n: The size of each batch.

    Yields:
        A list of elements of maximum length n.
    """
    if n < 1:
        raise ValueError("n must be at least one")

    batch: List[T] = []
    for item in iterable:
        batch.append(item)
        if len(batch) == n:
            yield batch
            batch = []

    if batch:
        yield batch
