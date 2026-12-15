"""Build an inference-only wheel from the pinned Spotify Basic Pitch release."""

from __future__ import annotations

import hashlib
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from urllib.request import urlopen
from zipfile import ZipFile

from hatchling.builders.hooks.plugin.interface import BuildHookInterface

URL = (
    "https://files.pythonhosted.org/packages/99/0e/"
    "3a36d22562daeb0ae3c78ac78da3f8dba96543c5576ed57d4acb8ddbab5b/"
    "basic_pitch-0.4.0-py2.py3-none-any.whl"
)
SHA256 = "738adb503aae7fdfc7d1e1511aa0ce35052315f260a19531ef4c356708425db0"
FILES = (
    "__init__.py",
    "constants.py",
    "commandline_printing.py",
    "inference.py",
    "note_creation.py",
    "saved_models/icassp_2022/nmp.onnx",
)


class OnnxBuild(BuildHookInterface):
    """Keep inference code, the ONNX graph and both upstream notices intact."""

    def initialize(self, version: str, build_data: dict[str, Any]) -> None:
        """Validate the upstream wheel before reading any entries."""
        with urlopen(URL, timeout=60) as response:
            payload = response.read(1_000_000)
        if hashlib.sha256(payload).hexdigest() != SHA256:
            raise ValueError("Unexpected Basic Pitch wheel digest")
        self.temp = TemporaryDirectory()
        with ZipFile(BytesIO(payload)) as archive:
            for name in (*FILES, "LICENSE", "NOTICE"):
                prefix = (
                    "basic_pitch-0.4.0.dist-info"
                    if name in ("LICENSE", "NOTICE")
                    else "basic_pitch"
                )
                path = Path(self.temp.name) / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(archive.read(f"{prefix}/{name}"))
                build_data["force_include"][str(path)] = f"basic_pitch/{name}"

    def finalize(
        self, version: str, build_data: dict[str, Any], artifact_path: str
    ) -> None:
        """Remove the temporary build inputs."""
        self.temp.cleanup()
