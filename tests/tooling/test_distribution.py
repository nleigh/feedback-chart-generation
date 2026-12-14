from __future__ import annotations

import json
import importlib.metadata
import os
from pathlib import Path
import shutil
import subprocess
import wave
import sys
import tarfile
import tomllib
import venv
import zipfile

from src.security.safepath import safe_join


class TestDistribution:
    """Build real artifacts and verify imports and forbidden-content exclusions."""

    def test_wheel_namespace_and_sdist_exclusions(self, tmp_path: Path) -> None:
        root = Path(__file__).resolve().parents[2]
        project = tomllib.loads((root / "pyproject.toml").read_text())
        for requirement in project["build-system"]["requires"]:
            name, version = requirement.split("==")
            assert importlib.metadata.version(name) == version
        source = tmp_path / "source"
        source.mkdir()
        from src.worker_paths import WORKERS

        for relative in WORKERS:
            (source / relative).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(root / relative, source / relative)
        for name in ("pyproject.toml", "README.md", "LICENSE", "MANIFEST.in"):
            shutil.copyfile(root / name, source / name)
        shutil.copytree(
            root / "src",
            source / "src",
            ignore=shutil.ignore_patterns("__pycache__", "*.egg-info"),
        )
        for name in (
            "tests",
            "test_data",
            "data",
            "reports",
            "docs",
            "milestones",
            "checkpoints",
            "tools",
            "gui",
            ".worktrees",
            ".implementation-worktree",
            ".review-worktree",
        ):
            directory = source / name
            directory.mkdir()
            (directory / "PRIVATE_CANARY.txt").write_text("must not ship")
        (source / "src" / "PRIVATE_CANARY.bin").write_bytes(b"must not ship")
        output = tmp_path / "artifacts"
        output.mkdir()
        for operation in ("build_wheel", "build_sdist"):
            built = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    f"from setuptools.build_meta import {operation}; "
                    f"import sys; {operation}(sys.argv[1])",
                    str(output),
                ],
                cwd=source,
                capture_output=True,
                text=True,
                timeout=60,
            )
            assert built.returncode == 0, built.stdout + built.stderr
        wheels = list(output.glob("*.whl"))
        assert len(wheels) == 1
        with zipfile.ZipFile(wheels[0]) as archive:
            names = archive.namelist()
            for relative in WORKERS:
                assert f"src/workers/{Path(relative).name}" in names
            assert "src/__init__.py" in names
            assert "src/security/safepath.py" in names
            assert "src/pipeline/presets/default.yaml" in names
            assert all(
                name.startswith("src/") or ".dist-info/" in name for name in names
            )
            assert not any("PRIVATE_CANARY" in name for name in names)
        smoke = subprocess.run(
            [
                sys.executable,
                "-I",
                "-S",
                "-c",
                "import sys,json; sys.path.insert(0,sys.argv[1]); "
                "from src.security.safepath import safe_join; "
                "print(json.dumps(safe_join(sys.argv[2], 'test.txt')))",
                str(wheels[0]),
                str(tmp_path),
            ],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert smoke.returncode == 0, smoke.stderr
        assert Path(json.loads(smoke.stdout)) == tmp_path / "test.txt"
        environment = tmp_path / "venv"
        venv.EnvBuilder(with_pip=True).create(environment)
        binaries = environment / ("Scripts" if os.name == "nt" else "bin")
        python = binaries / ("python.exe" if os.name == "nt" else "python")
        installed = subprocess.run(
            [
                str(python),
                "-m",
                "pip",
                "install",
                "--no-index",
                "--no-deps",
                "--disable-pip-version-check",
                str(wheels[0]),
            ],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert installed.returncode == 0, installed.stdout + installed.stderr
        command = binaries / (
            "feedback-chart-generation.exe"
            if os.name == "nt"
            else "feedback-chart-generation"
        )
        help_result = subprocess.run(
            [str(command), "--help"],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert help_result.returncode == 0, help_result.stderr
        assert "--audio" in help_result.stdout
        assert "--crnn_checkpoint_path" in help_result.stdout
        for subcommand, option in (
            ("chart", "--qa-mode"),
            ("chart-long", "--plan-only"),
        ):
            installed_help = subprocess.run(
                [str(command), subcommand, "--help"],
                cwd=tmp_path,
                capture_output=True,
                text=True,
                timeout=30,
            )
            assert installed_help.returncode == 0, installed_help.stderr
            assert option in installed_help.stdout
        if shutil.which("ffprobe"):
            audio = tmp_path / "synthetic.wav"
            with wave.open(str(audio), "wb") as stream:
                stream.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
                stream.writeframes(b"\x00\x04" * 8000)
            plan = subprocess.run(
                [str(command), "chart-long", str(audio), "--plan-only"],
                cwd=tmp_path,
                capture_output=True,
                text=True,
                timeout=30,
            )
            assert plan.returncode == 0, plan.stderr
            assert "planned (1 selected)" in plan.stdout
        assert not (tmp_path / "logs").exists()
        sdists = list(output.glob("*.tar.gz"))
        assert len(sdists) == 1
        with tarfile.open(sdists[0]) as archive:
            names = archive.getnames()
            extracted = tmp_path / "extracted"
            extracted.mkdir()
            for member in archive.getmembers():
                target = Path(safe_join(str(extracted), member.name))
                if member.isdir():
                    target.mkdir(parents=True, exist_ok=True)
                else:
                    assert member.isfile()
                    target.parent.mkdir(parents=True, exist_ok=True)
                    stream = archive.extractfile(member)
                    assert stream is not None
                    with stream, target.open("xb") as destination:
                        shutil.copyfileobj(stream, destination)
        assert any(name.endswith("/src/__init__.py") for name in names)
        assert not any("PRIVATE_CANARY" in name for name in names)
        rebuilt_output = tmp_path / "rebuilt"
        rebuilt_output.mkdir()
        rebuilt = subprocess.run(
            [
                sys.executable,
                "-c",
                "from setuptools.build_meta import build_wheel; "
                "import sys; build_wheel(sys.argv[1])",
                str(rebuilt_output),
            ],
            cwd=next(extracted.iterdir()),
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert rebuilt.returncode == 0, rebuilt.stdout + rebuilt.stderr
        with zipfile.ZipFile(next(rebuilt_output.glob("*.whl"))) as archive:
            rebuilt_names = set(archive.namelist())
        with zipfile.ZipFile(wheels[0]) as archive:
            assert rebuilt_names == set(archive.namelist())
