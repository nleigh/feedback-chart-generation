from __future__ import annotations

import hashlib
from importlib.metadata import version
import json
from pathlib import Path
from typing import Any

import soundfile as sf
import yaml

CONTRACT = "demucs-stem-cache-v1"
STEMS = frozenset({"drums", "bass", "other", "vocals", "guitar", "piano", "backing"})


def file_digest(path: str | Path) -> str:
    """Hash complete file bytes without caching a mutable path's identity."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def separator_identity() -> str | None:
    """Identify installed fixed Demucs code/config and existing checkpoint bytes.

    Performs no model load or download. Unknown layouts or missing local weights
    disable reuse; the next fresh separation can provision the standard cache.
    """
    try:
        import demucs
        import torch

        root = Path(demucs.__file__).parent
        config_path = root / "remote" / "htdemucs_6s.yaml"
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        signatures = config["models"]
        if not isinstance(signatures, list) or not signatures:
            return None
        entries = {}
        for line in (root / "remote" / "files.txt").read_text().splitlines():
            line = line.strip()
            if not line or line.startswith(("#", "root:")):
                continue
            if Path(line).name != line:
                return None
            signature = line.split("-", 1)[0]
            if signature in entries:
                return None
            entries[signature] = line
        weights = Path(torch.hub.get_dir()) / "checkpoints"
        identity: dict[str, Any] = {
            "contract": CONTRACT,
            "model": "htdemucs_6s",
            "shifts": 1,
            "config": file_digest(config_path),
            "catalog": file_digest(root / "remote" / "files.txt"),
            "weights": [file_digest(weights / entries[sig]) for sig in signatures],
            "code": {
                path.name: file_digest(path) for path in sorted(root.glob("*.py"))
            },
            "runner": file_digest(
                Path(__file__).parents[1] / "ml" / "demucs_runner.py"
            ),
            "packages": {
                name: version(name)
                for name in ("demucs", "torch", "torchaudio", "julius", "soundfile")
            },
        }
        return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    except (OSError, ValueError, KeyError, TypeError, ImportError, yaml.YAMLError):
        return None


def capture_stems(
    stems: dict[str, str], input_digest: str, identity: str
) -> dict[str, Any]:
    """Capture content and audio metadata for a complete, valid stem set."""
    if set(stems) != STEMS or len({Path(p).resolve() for p in stems.values()}) != len(
        STEMS
    ):
        raise ValueError("Cache requires seven distinct named stem files.")
    files = {}
    audio_contract = None
    for name, path in stems.items():
        before = file_digest(path)
        info = sf.info(path)
        contract = (info.samplerate, info.channels, info.frames)
        if info.frames <= 0 or info.channels != 2 or info.samplerate != 44100:
            raise ValueError("Cache requires nonempty stereo 44.1 kHz stems.")
        if audio_contract is not None and contract != audio_contract:
            raise ValueError("Cached stems must have matching audio dimensions.")
        audio_contract = contract
        if file_digest(path) != before:
            raise ValueError("Stem changed while recording cache evidence.")
        files[name] = {"sha256": before, "audio": list(contract)}
    return {
        "contract": CONTRACT,
        "input_sha256": input_digest,
        "separator_sha256": identity,
        "stems": files,
    }


def verified_stems(
    stems: dict[str, str], evidence: object, input_digest: str, identity: str | None
) -> bool:
    """Reject missing, legacy or changed separator cache evidence."""
    if identity is None or not isinstance(evidence, dict):
        return False
    try:
        return evidence == capture_stems(stems, input_digest, identity)
    except (OSError, ValueError, RuntimeError, TypeError):
        return False


def decoded_digest(path: Path) -> str:
    """Identify ordered sample frames independently of container timestamps."""
    digest = hashlib.sha256(b"pcm-f32le-v1")
    with sf.SoundFile(path) as stream:
        digest.update(str((stream.samplerate, stream.channels, stream.frames)).encode())
        for block in stream.blocks(blocksize=65536, dtype="float32", always_2d=True):
            digest.update(block.astype("<f4", copy=False).tobytes())
    return digest.hexdigest()


def require_short_audio(path: Path) -> None:
    """Reject unknown and long recordings before loading samples into RAM."""
    info = sf.info(path)
    if info.frames <= 0 or info.samplerate <= 0 or info.frames > 600 * info.samplerate:
        raise ValueError(
            "Use chart-long for unknown durations or audio over ten minutes"
        )


def demucs_files(audio: Path, folder: Path) -> dict[str, str]:
    """Reuse only a complete verified separation and publish its receipt last."""
    import subprocess
    import sys
    from tempfile import TemporaryDirectory

    source = decoded_digest(audio)
    identity = separator_identity()
    receipt = folder / "receipt.json"
    paths = {key: str(folder / f"{key}.wav") for key in STEMS}
    try:
        evidence = json.loads(receipt.read_bytes())
    except (OSError, ValueError):
        evidence = None
    if not verified_stems(paths, evidence, source, identity):
        folder.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=folder) as temp:
            stage = Path(temp)
            subprocess.run(
                [sys.executable, "-m", "src.ml.demucs_runner", str(audio), str(stage)],
                check=True,
            )
            fresh = {key: str(stage / f"{key}.wav") for key in STEMS}
            current = separator_identity()
            if source != decoded_digest(audio) or (identity and identity != current):
                raise ValueError("Input or separator changed during extraction")
            meta = capture_stems(fresh, source, current or "unverified")
            if sf.info(audio).frames != sf.info(fresh["guitar"]).frames:
                raise ValueError("Separated stems have a different timeline")
            staged_receipt = stage / "receipt.json"
            staged_receipt.write_text(json.dumps(meta), encoding="utf-8")
            receipt.unlink(missing_ok=True)
            for key, path in fresh.items():
                Path(path).replace(paths[key])
            staged_receipt.replace(receipt)
    return {key: paths[key] for key in sorted(STEMS - {"backing"})}


def candidate_inputs(audio: Path, rhythm: Path | None, worker: Path) -> dict[str, str]:
    """Bind candidate reuse to the exact sources and extractor."""
    return {
        "audio": file_digest(audio),
        "rhythm": file_digest(rhythm) if rhythm and rhythm.is_file() else "none",
        "worker": file_digest(worker),
    }


def verified_candidates(path: Path, inputs: dict[str, str]) -> bool:
    """Ignore incomplete attempts and modified candidates."""
    try:
        return json.loads(path.with_suffix(".receipt.json").read_bytes()) == {
            **inputs,
            "output": file_digest(path),
        }
    except (OSError, ValueError):
        return False
