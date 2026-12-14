from __future__ import annotations

import pytest
import redis
from pathlib import Path


@pytest.fixture(autouse=True)
def isolated_memory_broker(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Keep unit tests from discovering or clearing a real local Redis namespace."""

    def unavailable(*args, **kwargs):
        raise ConnectionError("Unit tests use explicit memory fallback")

    monkeypatch.setattr(redis.Redis, "from_url", unavailable)
    monkeypatch.setenv("PIPELINE_PUBLICATION_ROOT", str(tmp_path / "publications"))
