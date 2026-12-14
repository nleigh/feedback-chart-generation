from __future__ import annotations

import hashlib
import os
from pathlib import Path
import stat
import tempfile
from typing import Any
import zipfile

from src.security.atomic_directory import publish_directory, require_fresh_destination
from src.security.safepath import safe_join


def _regular(path: Path) -> None:
    attributes = path.lstat()
    if not stat.S_ISREG(attributes.st_mode) or getattr(
        attributes, "st_file_attributes", 0
    ) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0):
        raise ValueError("Native inventory contains a non-regular file")


def _verify_file(path: Path, size: int, digest: str) -> None:
    _regular(path)
    if path.stat().st_size != size:
        raise ValueError("Native file size differs from pinned inventory")
    hasher = hashlib.sha256()
    count = 0
    with path.open("rb") as stream:
        while chunk := stream.read(65536):
            count += len(chunk)
            if count > size:
                raise ValueError("Native file exceeds pinned size")
            hasher.update(chunk)
    if count != size or hasher.hexdigest() != digest:
        raise ValueError("Native file hash differs from pinned inventory")


def verify_install(directory: Path, profile: dict[str, Any]) -> None:
    """Verify the entire flat pinned installation without executing its contents."""
    require_fresh_destination(directory / ".verification-probe")
    files = profile["files"]
    if not directory.is_dir() or {p.name for p in directory.iterdir()} != set(files):
        raise ValueError("Native installation inventory differs from pinned files")
    for name, entry in files.items():
        path = Path(safe_join(str(directory), name))
        _verify_file(path, entry["bytes"], entry["sha256"])
        if os.name != "nt" and stat.S_IMODE(path.stat().st_mode) != (
            0o755 if entry["unix_mode"] & 0o111 else 0o644
        ):
            raise ValueError("Native file permissions differ from pinned policy")


def install_archive(archive: Path, destination: Path, profile: dict[str, Any]) -> Path:
    """Verify a pinned ZIP and atomically publish a complete fresh installation."""
    _verify_file(archive, profile["archive_bytes"], profile["archive_sha256"])
    if destination.exists():
        verify_install(destination, profile)
        return destination
    require_fresh_destination(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".native-", dir=destination.parent) as temp:
        staged = Path(temp) / "payload"
        staged.mkdir()
        with zipfile.ZipFile(archive) as bundle:
            members = bundle.infolist()
            files = profile["files"]
            if len(members) != len(files) or len(members) > 100:
                raise ValueError("Native archive member count differs from inventory")
            seen = set()
            for member in members:
                name = member.filename
                target = Path(safe_join(str(staged), name))
                mode = member.external_attr >> 16
                if (
                    name not in files
                    or name.casefold() in seen
                    or target.parent != staged.resolve()
                    or member.is_dir()
                    or stat.S_IFMT(mode) not in (0, stat.S_IFREG)
                    or member.flag_bits & 1
                ):
                    raise ValueError(
                        "Native archive has an unexpected or linked member"
                    )
                seen.add(name.casefold())
                entry = files[name]
                if member.file_size != entry["bytes"]:
                    raise ValueError("Native member size differs from pinned inventory")
                with bundle.open(member) as source, target.open("xb") as output:
                    remaining = entry["bytes"]
                    while chunk := source.read(min(65536, remaining + 1)):
                        remaining -= len(chunk)
                        if remaining < 0:
                            raise ValueError("Native member exceeds pinned size")
                        output.write(chunk)
                target.chmod(0o755 if entry["unix_mode"] & 0o111 else 0o644)
        verify_install(staged, profile)
        publish_directory(staged, destination)
    return destination
