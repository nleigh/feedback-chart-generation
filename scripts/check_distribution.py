"""Check publishable source, sdists and wheels without extracting archives."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path, PurePosixPath
import subprocess
import tarfile
import zipfile

NOTICES = {
    "KONG_PIANO_TRANSCRIPTION_MIT.txt": "3e34153b2e7902bf0ba1d2c010678b7addf9a7ba0fc6e09fce862f183f78b37d",
    "SONY_HFT_TRANSFORMER_MIT.txt": "9aa64a38fbf8d60391ff2960a055fbe113bc89ed842edb8aebcaba015b1348f5",
}
BLOCKED = {
    ".patch",
    ".pth",
    ".pt",
    ".ckpt",
    ".safetensors",
    ".onnx",
    ".gguf",
    ".wav",
    ".mp3",
    ".ogg",
    ".flac",
    ".feedpak",
    ".mid",
    ".gp5",
    ".pem",
    ".key",
    ".pkl",
    ".bin",
    ".npz",
    ".m4a",
    ".mp4",
    ".opus",
}
ROOT = Path(__file__).resolve().parents[1]


def check_files(names: list[str], notices: dict[str, bytes]) -> None:
    """Require known licenses and reject unapproved data or private assets."""
    required = {"LICENSE", "THIRD_PARTY_NOTICES.md", *NOTICES}
    for name in names:
        path = PurePosixPath(name)
        lower = path.name.lower()
        if (
            path.suffix.lower() in BLOCKED
            or lower
            in {"audiofret_tokenizer.json", "tokenizer.json", "sync_tart_patches.py"}
            or (lower.startswith(".env") and lower != ".env.example")
            or {"local_tools", ".opencode", "scratch", "checkpoints"} & set(path.parts)
        ):
            raise ValueError(f"Excluded file in distribution: {name}")
        required.discard(path.name)
    if required:
        raise ValueError(f"Missing notices: {sorted(required)}")
    for name, expected in NOTICES.items():
        if (
            hashlib.sha256(notices[name].replace(b"\r\n", b"\n")).hexdigest()
            != expected
        ):
            raise ValueError(
                f"Verify upstream license and update reviewed digest: {name}"
            )


def check_release(archive: Path | None = None) -> None:
    """Inspect the tracked source tree or one built archive."""
    notices = {}
    if archive is None:
        names = (
            subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT)
            .decode()
            .strip("\0")
            .split("\0")
        )
        notices = {name: (ROOT / "licenses" / name).read_bytes() for name in NOTICES}
    elif archive.suffix == ".whl":
        with zipfile.ZipFile(archive) as wheel:
            names = wheel.namelist()
            for entry in names:
                if PurePosixPath(entry).name in NOTICES:
                    notices[PurePosixPath(entry).name] = wheel.read(entry)
    else:
        with tarfile.open(archive, "r:gz") as dist:
            names = [m.name for m in dist if m.isfile()]
            for entry in names:
                if PurePosixPath(entry).name in NOTICES:
                    handle = dist.extractfile(entry)
                    if handle is None:
                        raise ValueError(entry)
                    notices[PurePosixPath(entry).name] = handle.read()
    check_files(names, notices)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifacts", type=Path, nargs="*")
    args = parser.parse_args()
    check_release()
    for artifact in args.artifacts:
        check_release(artifact)
