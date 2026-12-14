from __future__ import annotations

import json
import logging
import os
from logging.handlers import RotatingFileHandler
from pathlib import Path
import sys
from datetime import UTC, datetime

# Create global logs directory
LOG_DIR = Path(os.environ.get("CHART_LOG_DIR", "logs"))
LOG_FILE = LOG_DIR / "feedback.log"


class JSONFormatter(logging.Formatter):
    """Render one log record as a single structured JSON object."""

    def format(self, record: logging.LogRecord) -> str:
        """Format a log record with correlation and exception fields."""
        log_record = {
            "timestamp": datetime.fromtimestamp(record.created, UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "job_id": getattr(record, "job_id", None),
            "artifact_id": getattr(record, "artifact_id", None),
            "stage": getattr(record, "stage", None),
            "traceback": (
                self.formatException(record.exc_info) if record.exc_info else None
            ),
        }
        return json.dumps(log_record)


JsonFormatter = JSONFormatter


def get_job_logger(
    job_id: str,
    stage: str = "",
    artifact_id: str | None = None,
    logger_name: str = "feedback.pipeline",
) -> logging.LoggerAdapter:
    """Return a logger adapter carrying job, artifact, and stage context."""
    return logging.LoggerAdapter(
        setup_logger(logger_name),
        {
            "job_id": job_id,
            "artifact_id": artifact_id,
            "stage": stage,
        },
    )


def setup_logger(name: str) -> logging.Logger:
    """Create a console and rotating-file application logger."""
    logger = logging.getLogger(name)

    # If the logger already has handlers, avoid adding duplicates
    if logger.handlers:
        return logger

    log_level_str = os.environ.get("LOG_LEVEL", "INFO").upper()
    level = getattr(logging, log_level_str, logging.INFO)
    logger.setLevel(level)

    log_format = os.environ.get("LOG_FORMAT", "json").lower()

    if log_format == "json":
        formatter: logging.Formatter = JSONFormatter()
    else:
        formatter = logging.Formatter(
            "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
        )

    # Console Handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)

    # Rotating File Handler (50 MB max per file, keep 3 backups)
    try:
        LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(
            LOG_FILE, maxBytes=50 * 1024 * 1024, backupCount=3
        )
    except OSError:
        console_handler.setStream(sys.stderr)
        logger.addHandler(console_handler)
        logger.warning(
            "File logging unavailable. Set CHART_LOG_DIR to a writable folder."
        )
    else:
        file_handler.setFormatter(formatter)
        logger.addHandler(console_handler)
        logger.addHandler(file_handler)

    # Prevent propagation to the root logger to avoid duplicate prints
    logger.propagate = False

    return logger
