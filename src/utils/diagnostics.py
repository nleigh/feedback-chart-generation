from __future__ import annotations

import platform
import sys
import zipfile
from datetime import datetime
from pathlib import Path


def export_diagnostics(output_dir: str, log_file: str | None = None) -> str:
    """
    Bundles system info and log files into a zip archive for debugging.

    Args:
        output_dir: Directory where the zip file should be saved.
        log_file: Optional path to the main log file to include.

    Returns:
        The path to the generated zip file.
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    zip_path = Path(output_dir) / f"feedback_diagnostics_{timestamp}.zip"
    zip_path.parent.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        # System Info
        sys_info = (
            f"OS: {platform.system()} {platform.release()} ({platform.version()})\n"
            f"Machine: {platform.machine()}\n"
            f"Processor: {platform.processor()}\n"
            f"Python Version: {sys.version}\n"
        )
        zf.writestr("system_info.txt", sys_info)

        # Log File
        if log_file and Path(log_file).exists():
            zf.write(log_file, arcname=Path(log_file).name)

    return str(zip_path)
