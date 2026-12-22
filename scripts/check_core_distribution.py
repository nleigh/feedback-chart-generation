from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys


def _run(args: list[str], root: Path, env: dict[str, str], log: Path) -> None:
    with log.open("xb") as output:
        result = subprocess.run(
            args,
            cwd=root,
            env=env,
            stdout=output,
            stderr=subprocess.STDOUT,
            timeout=600,
            check=False,
        )
    if result.returncode:
        raise RuntimeError(f"Command failed ({result.returncode}); see {log}")


def main() -> None:
    """Build and qualify the frozen core profile without changing the active venv."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    if sys.version_info[:3] != (3, 11, 15):
        parser.error("Core qualification requires Python 3.11.15")
    uv = shutil.which("uv")
    if uv is None:
        parser.error("Core qualification requires uv 0.11.17")
    actual = subprocess.run(
        [uv, "--version"], capture_output=True, text=True, timeout=10, check=True
    ).stdout.strip()
    if actual.split()[:2] != ["uv", "0.11.17"]:
        parser.error(f"Expected uv 0.11.17, found {actual}")
    root = Path(__file__).resolve().parents[1]
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    environment = output / "venv"
    env = dict(os.environ)
    env["UV_PROJECT_ENVIRONMENT"] = str(environment)
    env["UV_PYTHON_DOWNLOADS"] = "never"
    env.pop("PYTHONPATH", None)
    common = ["--offline"] if args.offline else []
    build_extra = ["--no-build-isolation"] if args.offline else []
    wheels = output / "wheels"
    _run(
        [
            uv,
            "build",
            "--wheel",
            "--python",
            sys.executable,
            "--out-dir",
            str(wheels),
            *build_extra,
            *common,
            str(root),
        ],
        root,
        env,
        output / "build.log",
    )
    built = list(wheels.glob("*.whl"))
    if len(built) != 1:
        raise RuntimeError("Expected exactly one wheel")
    _run(
        [
            uv,
            "sync",
            "--locked",
            "--no-dev",
            "--no-install-project",
            "--python",
            sys.executable,
            "--project",
            str(root),
            *common,
        ],
        root,
        env,
        output / "sync.log",
    )
    python = environment / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    _run(
        [
            uv,
            "pip",
            "install",
            "--python",
            str(python),
            "--no-index",
            "--no-deps",
            str(built[0]),
        ],
        output,
        env,
        output / "install.log",
    )
    _run(
        [
            str(python),
            "-I",
            str(root / "scripts/qualify_core_install.py"),
            str(output / "operations"),
        ],
        output,
        env,
        output / "operations.log",
    )
    operation_result = json.loads(
        (output / "operations/report.json").read_text(encoding="utf-8")
    )
    report = {
        "status": "passed",
        "python": platform.python_version(),
        "platform": platform.platform(),
        "runner": {
            name: os.environ.get(name)
            for name in ("ImageOS", "ImageVersion", "RUNNER_OS", "RUNNER_ARCH")
        },
        "uv": actual,
        "wheel_sha256": hashlib.sha256(built[0].read_bytes()).hexdigest(),
        "inputs": {
            name: hashlib.sha256((root / name).read_bytes()).hexdigest()
            for name in ("pyproject.toml", "uv.lock", "scripts/qualify_core_install.py")
        },
        "operations": operation_result,
        "scope": "Fresh frozen core environment and installed wheel operations; no optional runtime qualification",
    }
    (output / "report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(
        "Core distribution qualification passed. See report.json in the output directory."
    )


if __name__ == "__main__":
    main()
