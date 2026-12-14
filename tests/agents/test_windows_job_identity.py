"""Real Windows job identity and collision controls."""

from __future__ import annotations

import ctypes
import os
import sys
from uuid import uuid4

import pytest

from src.agents.windows_job import WindowsJobProcess, _ExtendedLimits
from src.agents.windows_job_identity import named_job_present, validate_job_name


class TestJobNameValidation:
    @pytest.mark.parametrize(
        "value", [None, "", "Global\\other", "Local\\other", "x" * 300]
    )
    def test_rejects_non_ingestion_identity(self, value):
        with pytest.raises(ValueError, match="identity"):
            validate_job_name(value)


@pytest.mark.skipif(os.name != "nt", reason="Windows job API")
class TestNamedJobOwnership:
    def test_queries_do_not_keep_closed_job_alive(self):
        name = f"Local\\FeedBackIngestion-{uuid4().hex}"
        assert not named_job_present(name)
        child = WindowsJobProcess(
            [sys._base_executable, "-c", "raise SystemExit(7)"], job_name=name
        )
        try:
            assert child.wait(5) == 7
            for _ in range(10):
                assert named_job_present(name)
        finally:
            child.close()
        assert not named_job_present(name)

    def test_duplicate_creation_preserves_existing_job_and_limits(self):
        name = f"Local\\FeedBackIngestion-{uuid4().hex}"
        command = [sys._base_executable, "-c", "import time; time.sleep(30)"]
        child = WindowsJobProcess(
            command,
            job_name=name,
            memory_limit_bytes=128 * 1024**2,
            active_process_limit=4,
        )
        try:
            with pytest.raises(FileExistsError, match="already exists"):
                WindowsJobProcess(
                    command,
                    job_name=name,
                    memory_limit_bytes=64 * 1024**2,
                    active_process_limit=1,
                )
            assert child.poll() is None
            limits = _ExtendedLimits()
            assert child._kernel.QueryInformationJobObject(
                child._job, 9, ctypes.byref(limits), ctypes.sizeof(limits), None
            )
            assert limits.job_memory == 128 * 1024**2
            assert limits.basic.active == 4
            assert named_job_present(name)
        finally:
            child.close()
        assert not named_job_present(name)
