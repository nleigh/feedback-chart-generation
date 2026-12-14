from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Any
import zipfile


def verify_feedpak_archive(feedpak_path: Path) -> list[str]:
    """Verify manifest structure, audio playability, and JSON schema of a .feedpak container.

    Parameters
    ----------
    feedpak_path : Path
        Path to the .feedpak (or .sloppak / .zip) archive.

    Returns
    -------
    list[str]
        List of error strings encountered. Empty if valid.
    """
    from src.packaging.validation import validate_package

    if not feedpak_path.exists():
        return ["File does not exist"]
    if feedpak_path.stat().st_size == 0:
        return ["Archive file is 0 bytes (empty)"]
    try:
        with zipfile.ZipFile(feedpak_path) as archive:
            validate_package(archive)
            if corrupted := archive.testzip():
                return [f"Corrupted zip entry detected: {corrupted}"]
    except Exception as exc:
        return [f"Invalid package: {exc}"]
    return []


def scan_dataset_health(input_dir: str | Path) -> dict[str, Any]:
    """Recursively scan directory for archives and generate structured health report.

    Parameters
    ----------
    input_dir : str | Path
        Target directory to scan for .feedpak / .sloppak archives.

    Returns
    -------
    dict[str, Any]
        Structured health report summary dictionary.
    """
    target_path = Path(input_dir)
    reports: list[dict[str, Any]] = []

    total_archives = 0
    valid_archives = 0
    corrupted_archives = 0

    if not target_path.exists():
        return {
            "scanned_directory": str(input_dir),
            "error": "Input directory does not exist",
            "total_archives": 0,
            "valid_archives": 0,
            "corrupted_archives": 0,
            "reports": [],
        }

    for file_path in target_path.rglob("*"):
        if not file_path.is_file():
            continue

        ext = file_path.suffix.lower()
        if ext in (".feedpak", ".sloppak", ".zip"):
            total_archives += 1
            errors = verify_feedpak_archive(file_path)
            is_valid = len(errors) == 0
            if is_valid:
                valid_archives += 1
            else:
                corrupted_archives += 1

            reports.append(
                {
                    "file_path": str(file_path),
                    "file_type": ext.lstrip("."),
                    "is_valid": is_valid,
                    "errors": errors,
                }
            )

    return {
        "scanned_directory": str(target_path.resolve()),
        "total_archives": total_archives,
        "valid_archives": valid_archives,
        "corrupted_archives": corrupted_archives,
        "reports": reports,
    }


def main() -> None:
    """CLI entrypoint for dataset integrity and health check tool."""
    parser = argparse.ArgumentParser(
        description="Dataset Integrity & Health Check CLI tool."
    )
    parser.add_argument(
        "--input_dir",
        type=str,
        default="test_data",
        help="Input directory to recursively scan for archives.",
    )
    parser.add_argument(
        "--output_report",
        type=str,
        default=None,
        help="Path where structured JSON health report will be written.",
    )
    args = parser.parse_args()

    report = scan_dataset_health(args.input_dir)

    print("=== Dataset Health Check Summary ===")
    print(f"Scanned Directory: {report['scanned_directory']}")
    print(f"Total Archives: {report['total_archives']}")
    print(f"Valid Archives: {report['valid_archives']}")
    print(f"Corrupted Archives: {report['corrupted_archives']}")

    if args.output_report:
        os.makedirs(os.path.dirname(os.path.abspath(args.output_report)), exist_ok=True)
        with open(args.output_report, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(f"Report saved to {args.output_report}")

    if report["corrupted_archives"] > 0:
        print("Health Check Failed: Corrupted archives detected!")
        sys.exit(1)
    else:
        print("Health Check Passed cleanly.")
        sys.exit(0)


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent.parent
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    main()
