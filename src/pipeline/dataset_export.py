from __future__ import annotations

import argparse
from pathlib import Path
import sys

# Ensure project root is in sys.path when script is executed directly
project_root = Path(__file__).resolve().parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from typing import Any  # noqa: E402

from src.training.dataset_exporter import DatasetExporter  # noqa: E402


def export_dataset_pipeline(
    input_dir: str | Path, output_h5: str | Path
) -> dict[str, Any]:
    """Report rejection of retired placeholder .feedpak training export.

    Parameters
    ----------
    input_dir : str | Path
        Directory containing .feedpak archives.
    output_h5 : str | Path
        Output HDF5 dataset destination filepath.

    Returns
    -------
    dict[str, Any]
        Export execution report dictionary.
    """
    exporter = DatasetExporter(output_h5_path=output_h5)
    return exporter.batch_export_directory(input_dir=input_dir)


def main() -> None:
    """Report disabled dataset export and exit unsuccessfully."""
    parser = argparse.ArgumentParser(
        description="Legacy Feedpak training export (disabled; no output is written)."
    )
    parser.add_argument(
        "--input_dir",
        type=str,
        default="test_data",
        help="Input directory containing processed .feedpak archives.",
    )
    parser.add_argument(
        "--output_h5",
        type=str,
        default="test_data/export_dataset.h5",
        help="Output HDF5 dataset filepath.",
    )
    args = parser.parse_args()

    report = export_dataset_pipeline(args.input_dir, args.output_h5)
    print("=== Dataset Export Summary ===")
    print(f"Total Exported: {report['total_exported']}")
    print(f"Failed Count: {report['failed_count']}")
    if report.get("error"):
        print(report["error"], file=sys.stderr)
        if report.get("input_error"):
            print(report["input_error"], file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
