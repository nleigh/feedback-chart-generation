"""CLI wrapper around `src.utils.doctor` for local environment diagnostics."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.doctor import inspect_project as _inspect_project  # noqa: E402


def inspect_project() -> dict[str, Any]:
    """Return actionable environment diagnostics without changing the machine."""
    return _inspect_project(project_root=PROJECT_ROOT)


def main() -> None:
    """Print project diagnostics as JSON."""
    print(json.dumps(inspect_project(), indent=2))


if __name__ == "__main__":
    main()
