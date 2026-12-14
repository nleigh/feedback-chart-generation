"""Offline prerequisite checks for the six-stem separator."""

from __future__ import annotations

from importlib import metadata
import subprocess
import sys
import json
from pathlib import Path


def separator_problems(models: Path) -> list[str]:
    """Check the installed catalog and SW inputs without loading GPU libraries."""
    if __name__ != "__main__":
        from src.config import get_env

        interpreter = get_env("SEPARATOR_PYTHON")
        if interpreter:
            executable = Path(interpreter)
            if not executable.is_absolute() or not executable.is_file():
                return ["SEPARATOR_PYTHON must be an absolute installed interpreter"]
            try:
                result = subprocess.run(
                    [
                        str(executable),
                        "-I",
                        str(Path(__file__).resolve()),
                        str(models.resolve()),
                    ],
                    capture_output=True,
                    text=True,
                    check=True,
                    timeout=15,
                )
                issues = json.loads(result.stdout)
                if isinstance(issues, list) and all(
                    isinstance(issue, str) for issue in issues
                ):
                    return issues
            except (OSError, ValueError, subprocess.SubprocessError):
                pass
            return ["Cannot inspect the isolated separator environment"]
    folder = models / "guitar-separation/bs-roformer"
    checkpoint = "BS-Roformer-SW.ckpt"
    config = "BS-Roformer-SW.yaml"
    problems = []
    for name in (checkpoint, config):
        asset = folder / name
        try:
            if not asset.is_file() or asset.stat().st_size == 0:
                problems.append(f"Missing or empty {name}")
        except OSError:
            problems.append(f"Cannot inspect {name}")
    try:
        package = metadata.distribution("audio-separator")
        path = package.locate_file("audio_separator/models.json")
        catalog = json.loads(Path(str(path)).read_text(encoding="utf-8"))
    except metadata.PackageNotFoundError:
        return [*problems, "Install audio-separator with BS-Roformer-SW support"]
    except (OSError, ValueError):
        return [*problems, "Cannot read the audio-separator model catalog"]
    entries = (
        catalog.get("roformer_download_list") if isinstance(catalog, dict) else None
    )
    if not isinstance(entries, dict) or not any(
        isinstance(entry, dict) and entry.get(checkpoint) == config
        for entry in entries.values()
    ):
        problems.append(
            f"audio-separator {package.version} does not list {checkpoint} with {config}"
        )
    return problems


if __name__ == "__main__":
    from importlib.util import find_spec

    problems = separator_problems(Path(sys.argv[1]))
    problems.extend(
        f"Missing separator dependency {module}"
        for module in ("onnxruntime", "torch", "audio_separator")
        if find_spec(module) is None
    )
    print(json.dumps(problems))
