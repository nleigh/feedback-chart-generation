from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

FEEDPAK_EXPORT_DISABLED = (
    "Feedpak training export is disabled: the legacy exporter produced placeholder "
    "CQT features and unsupported labels. No output was written. "
    "See docs/feedpak_dataset_export.md for the replacement requirements."
)


class DatasetExporter:
    """Compatibility facade for the retired placeholder dataset exporter.

    Feedpak predictions are not reviewed reference annotations. Export remains
    disabled until real audio features and annotation provenance are supported.
    Constructor and method arguments remain accepted for existing callers.
    """

    def __init__(self, output_h5_path: str | Path, compression: str = "gzip") -> None:
        self.output_h5_path = Path(output_h5_path)
        self.compression = compression

    def export_feedpak_to_h5(
        self,
        feedpak_path: str | Path,
        dataset_name: str | None = None,
        max_frames: int | None = None,
    ) -> bool:
        """Reject legacy export without reading archives or modifying output."""
        logger.error(FEEDPAK_EXPORT_DISABLED)
        return False

    def batch_export_directory(self, input_dir: str | Path) -> dict[str, Any]:
        """Report disabled export and count rejected archives without opening them."""
        report: dict[str, Any] = {
            "status": "disabled",
            "total_exported": 0,
            "failed_count": 0,
            "error": FEEDPAK_EXPORT_DISABLED,
        }
        in_path = Path(input_dir)
        if not in_path.is_dir():
            report["input_error"] = "Input is not an existing directory"
            return report
        try:
            report["failed_count"] = sum(1 for _ in in_path.rglob("*.feedpak"))
        except OSError as exc:
            report["input_error"] = str(exc)
        return report
