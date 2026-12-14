"""Unit tests for the cross-process RTX 5090 GPU lockfile."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from src.utils.gpu_lock import (
    GPU_LOCK_TOKEN_ENV,
    CrossProcessGPULock,
    GPULockError,
    acquire_gpu_lock,
    read_gpu_lock_info,
)


class TestCrossProcessGPULock:
    """Validate atomic GPU locking, stale PID recovery, child inheritance, and force override."""

    def test_acquire_blocks_competing_holder_and_releases_cleanly(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        lock_file = tmp_path / ".gpu.lock"
        monkeypatch.delenv(GPU_LOCK_TOKEN_ENV, raising=False)

        with acquire_gpu_lock("stage1_train", lock_path=lock_file) as info:
            assert info is not None
            assert lock_file.is_file()
            assert read_gpu_lock_info(lock_file)["job"] == "stage1_train"

            monkeypatch.delenv(GPU_LOCK_TOKEN_ENV, raising=False)
            with pytest.raises(GPULockError, match="stage1_train"):
                with acquire_gpu_lock("hft_smoke", lock_path=lock_file):
                    pass

        assert not lock_file.exists()

    def test_recovers_stale_dead_pid_lock_automatically(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        lock_file = tmp_path / ".gpu.lock"
        monkeypatch.delenv(GPU_LOCK_TOKEN_ENV, raising=False)
        lock_file.write_text(
            json.dumps(
                {
                    "pid": 9999999,
                    "job": "crashed_job",
                    "token": "stale-token",
                    "acquired_at": "2026-11-22T00:00:00Z",
                }
            ),
            encoding="utf-8",
        )
        with acquire_gpu_lock("fresh_job", lock_path=lock_file) as info:
            assert info is not None
            assert info["job"] == "fresh_job"
            assert info["pid"] == os.getpid()
        assert not lock_file.exists()

    def test_child_token_inheritance_and_force_override(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        lock_file = tmp_path / ".gpu.lock"
        monkeypatch.delenv(GPU_LOCK_TOKEN_ENV, raising=False)

        parent = CrossProcessGPULock("chart_song", lock_path=lock_file)
        parent.acquire()
        try:
            with acquire_gpu_lock("tart_child", lock_path=lock_file) as inherited:
                assert inherited is not None
                assert inherited["job"] == "chart_song"
            assert lock_file.is_file()

            monkeypatch.delenv(GPU_LOCK_TOKEN_ENV, raising=False)
            with acquire_gpu_lock(
                "forced_job", lock_path=lock_file, force=True
            ) as forced:
                assert forced is not None
                assert forced["job"] == "forced_job"
        finally:
            parent.release()
        assert not lock_file.exists()
