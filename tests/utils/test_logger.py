from __future__ import annotations

import json
import logging
import sys
import uuid

import pytest

from src.utils.logger import JSONFormatter, get_job_logger, setup_logger


class TestJSONFormatter:
    """Test structured log rendering."""

    def test_exception_traceback_is_structured(self) -> None:
        """Render exception information into the traceback field."""
        try:
            raise ValueError("invalid chart")
        except ValueError:
            record = logging.LogRecord(
                "feedback.test",
                logging.ERROR,
                __file__,
                1,
                "processing failed",
                (),
                exc_info=sys.exc_info(),
            )

        payload = json.loads(JSONFormatter().format(record))

        assert payload["message"] == "processing failed"
        assert "ValueError: invalid chart" in payload["traceback"]
        assert payload["job_id"] is None
        assert payload["stage"] is None


class TestGetJobLogger:
    """Test correlation binding."""

    def test_adapter_injects_job_artifact_and_stage(self) -> None:
        """Bind correlation values to every adapted record."""
        adapter = get_job_logger(
            "job-1",
            "manifest_building",
            "artifact-1",
            logger_name=f"feedback.test.{uuid.uuid4().hex}",
        )

        assert adapter.extra["job_id"] == "job-1"
        assert adapter.extra["artifact_id"] == "artifact-1"
        assert adapter.extra["stage"] == "manifest_building"


class TestSetupLogger:
    """Test selectable application log formats."""

    @pytest.mark.parametrize(
        ("log_format", "formatter_type"),
        [("json", JSONFormatter), ("text", logging.Formatter)],
    )
    def test_configures_requested_format(
        self,
        monkeypatch: pytest.MonkeyPatch,
        log_format: str,
        formatter_type: type[logging.Formatter],
    ) -> None:
        """Retain text output while defaulting production to JSON."""
        monkeypatch.setenv("LOG_FORMAT", log_format)
        configured = setup_logger(f"feedback.test.{uuid.uuid4().hex}")

        try:
            assert configured.handlers
            for handler in configured.handlers:
                assert isinstance(handler.formatter, formatter_type)
                if log_format == "text":
                    assert not isinstance(handler.formatter, JSONFormatter)
        finally:
            for handler in configured.handlers:
                handler.close()
            configured.handlers.clear()
