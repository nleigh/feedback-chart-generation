"""Include only chart workers required by the installed extras."""

from __future__ import annotations

from pathlib import Path
import runpy

from setuptools.command.build_py import build_py


class BuildWorkers(build_py):
    """Copy the reviewed worker list alongside the Python package."""

    def run(self) -> None:
        """Build the package and its isolated worker scripts."""
        workers = runpy.run_path(str(Path(__file__).with_name("worker_paths.py")))[
            "WORKERS"
        ]

        super().run()
        target = Path(self.build_lib) / "src" / "workers"
        target.mkdir(parents=True, exist_ok=True)
        for relative in workers:
            self.copy_file(relative, str(target / Path(relative).name))
