from __future__ import annotations

import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import wave
from zipfile import ZipFile


def main() -> None:
    """Exercise an installed core wheel using authored audio in a fresh directory."""
    import src
    import yaml

    from src.packaging.validation import validate_package
    from src.packaging.zipper import create_feedpak

    module_path = Path(src.__file__).resolve()
    if not module_path.is_relative_to(Path(sys.prefix).resolve()):
        raise RuntimeError("Imported a package outside the active environment")
    root = Path(sys.argv[1]).resolve()
    root.mkdir(parents=True, exist_ok=False)
    stem = root / "guitar.wav"
    with wave.open(str(stem), "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(8000)
        audio.writeframes(b"\x00\x10\x00\xf0" * 4000)
    manifest = {
        "format_version": "2.0",
        "title": "Synthetic fixture",
        "artist": "Test",
        "duration": 1.0,
        "arrangements": [
            {
                "id": "lead",
                "name": "Lead",
                "type": "lead",
                "file": "arrangements/lead.json",
                "tuning": [0] * 6,
                "capo": 0,
            }
        ],
        "stems": [{"id": "guitar", "file": "stems/guitar.wav"}],
    }
    notes = {
        "notes": [{"t": 0.1, "d": 0.2, "string": 0, "fret": 3, "expectedMidi": 43}]
    }
    output = root / "core.feedpak"
    create_feedpak(
        str(output),
        yaml.safe_dump(manifest),
        {"arrangements/lead.json": json.dumps(notes)},
        {"stems/guitar.wav": str(stem)},
    )
    with ZipFile(output) as archive:
        validate_package(archive)
    notes["notes"][0]["t"] = 2.0
    invalid = root / "invalid.feedpak"
    try:
        create_feedpak(
            str(invalid),
            yaml.safe_dump(manifest),
            {"arrangements/lead.json": json.dumps(notes)},
            {"stems/guitar.wav": str(stem)},
        )
    except ValueError as exc:
        rejection = str(exc)
    else:
        raise RuntimeError("Invalid package accepted")
    if rejection != "Note exceeds song duration" or invalid.exists():
        raise RuntimeError("Invalid package was not rejected before publication")
    command = Path(sys.executable).with_name(
        "feedback-chart-generation.exe"
        if os.name == "nt"
        else "feedback-chart-generation"
    )
    help_result = subprocess.run(
        [str(command), "--help"], cwd=root, capture_output=True, text=True, timeout=30
    )
    missing = subprocess.run(
        [str(command), "--audio", "song.wav", "--output_dir", "output"],
        cwd=root,
        capture_output=True,
        text=True,
        timeout=30,
    )
    if help_result.returncode != 0 or "--audio" not in help_result.stdout:
        raise RuntimeError(help_result.stderr)
    if (
        missing.returncode != 2
        or "Pipeline dependency 'httpx' is missing" not in missing.stderr
        or "Traceback" in missing.stderr
        or (root / "output").exists()
    ):
        raise RuntimeError(missing.stderr)
    for options, expected in (
        (["chart", "--help"], "--qa-mode"),
        (["chart-long", "--help"], "--plan-only"),
        (["review", "--help"], "--session-review"),
    ):
        command_help = subprocess.run(
            [str(command), *options],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=30,
        )
        if command_help.returncode or expected not in command_help.stdout:
            raise RuntimeError(command_help.stderr or command_help.stdout)
    plan_result = subprocess.run(
        [str(command), "chart-long", str(stem), "--plan-only"],
        cwd=root,
        capture_output=True,
        text=True,
        timeout=30,
    )
    if plan_result.returncode or "planned (1 selected)" not in plan_result.stdout:
        raise RuntimeError(plan_result.stderr or plan_result.stdout)
    demo = subprocess.run(
        [str(command), "demo", "--out", "demo"],
        cwd=root,
        capture_output=True,
        text=True,
        timeout=30,
    )
    if demo.returncode or not (root / "demo" / "guitar.wav").is_file():
        raise RuntimeError(demo.stderr or demo.stdout)
    with ZipFile(root / "demo" / "demo.feedpak") as archive:
        validate_package(archive)
    heavy = {
        name: importlib.util.find_spec(name) is not None
        for name in ("torch", "tensorflow", "playwright", "fastapi", "openai")
    }
    if any(heavy.values()):
        raise RuntimeError(f"Unexpected optional modules: {heavy}")
    report = {
        "module_path": module_path.relative_to(Path(sys.prefix).resolve()).as_posix(),
        "installed": sorted(
            (d.metadata["Name"], d.version) for d in importlib.metadata.distributions()
        ),
        "package_validation": "passed",
        "invalid_package_rejection": rejection,
        "console_help_exit": help_result.returncode,
        "installed_chart_long_plan": "passed",
        "installed_demo": "passed",
        "missing_runtime_exit": missing.returncode,
        "heavy_modules_present": heavy,
        "scope": "Installed core package operations; no ML or optional-runtime qualification",
    }
    (root / "report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report))


if __name__ == "__main__":
    main()
