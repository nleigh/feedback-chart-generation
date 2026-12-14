"""Set up the locked contributor tools and optional CPU test dependencies."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys


def main() -> None:
    """Install the same Windows or Linux test environment used by CI."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--full", action="store_true", help="Install the CPU test stack."
    )
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    sync = ["uv", "sync", "--locked", "--python", "3.11.15", "--extra", "dev"]
    subprocess.run(sync, cwd=root, check=True)
    if args.full:
        python = (
            ["Scripts", "python.exe"] if sys.platform == "win32" else ["bin", "python"]
        )
        environment = root / os.environ.get("UV_PROJECT_ENVIRONMENT", ".venv")
        subprocess.run(
            [
                "uv",
                "pip",
                "install",
                "--python",
                str(environment.joinpath(*python)),
                "--torch-backend",
                "cpu",
                "-r",
                "requirements-dev-cpu.txt",
            ],
            cwd=root,
            check=True,
        )
        subprocess.run(
            ["uv", "pip", "check", "--python", str(environment.joinpath(*python))],
            cwd=root,
            check=True,
        )


if __name__ == "__main__":
    main()
