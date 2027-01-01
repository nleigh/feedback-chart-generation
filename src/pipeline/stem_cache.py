from __future__ import annotations

import hashlib
from importlib.metadata import version
import json
import logging
from pathlib import Path
import re
from typing import Any

import soundfile as sf
import yaml

from src.audio.admission import bounded_blocks
from src.audio.long_audio_splitter import MAX_SONG_SECONDS
from src.utils.hashing import file_sha256

CONTRACT = "demucs-stem-cache-v1"
logger = logging.getLogger(__name__)
STEMS = frozenset({"drums", "bass", "other", "vocals", "guitar", "piano", "backing"})


def file_digest(path: str | Path) -> str:
    """Hash complete file bytes without caching a mutable path's identity."""
    return file_sha256(path)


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
            "admission": file_digest(
                Path(__file__).parents[1] / "audio" / "admission.py"
            ),
            "libsndfile": sf.__libsndfile_version__,
            "packages": {
                name: version(name)
                for name in (
                    "demucs",
                    "torch",
                    "torchaudio",
                    "julius",
                    "soundfile",
                    "numpy",
                )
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


def _pcm_record(path: Path) -> dict[str, Any]:
    digest = hashlib.sha256(b"pcm-f32le-v1")
    with sf.SoundFile(path) as stream:
        digest.update(str((stream.samplerate, stream.channels, stream.frames)).encode())
        for block in bounded_blocks(stream):
            digest.update(block.astype("<f4", copy=False).tobytes())
        return {
            "preprocessing": "pcm-f32le-v1",
            "pcm_sha256": digest.hexdigest(),
            "sample_rate": stream.samplerate,
            "frames": stream.frames,
            "channel_order": ["mono"] if stream.channels == 1 else ["left", "right"],
        }


def decoded_digest(path: Path) -> str:
    """Identify ordered sample frames independently of container timestamps."""
    return str(_pcm_record(path)["pcm_sha256"])


def source_record(path: Path) -> dict[str, Any]:
    """Bind the input container to the ordered samples delivered to separation."""
    digest = file_digest(path)
    record = _pcm_record(path)
    if file_digest(path) != digest:
        raise ValueError("Input changed during decoding")
    return {"file_sha256": digest, **record}


def source_binding(source: dict[str, Any]) -> str:
    """Detect changes to the recorded container or PCM metadata."""
    return hashlib.sha256(json.dumps(source, sort_keys=True).encode()).hexdigest()


def compare_source(
    source: dict[str, Any], original: object, binding: object
) -> tuple[bool, str]:
    """Permit rewraps only when all sample and preprocessing fields match."""
    if (
        not isinstance(original, dict)
        or not isinstance(original.get("file_sha256"), str)
        or not re.fullmatch("[0-9a-f]{64}", original["file_sha256"])
        or binding != source_binding(original)
    ):
        return False, "invalid source evidence"
    if original != {**source, "file_sha256": original["file_sha256"]}:
        return False, "source changed"
    return True, "identical file" if source == original else "equivalent PCM"


def _cache_decision(
    paths: dict[str, str],
    evidence: object,
    source: dict[str, Any],
    identity: str | None,
) -> tuple[bool, str]:
    if not identity:
        return False, "unverified separator"
    if not isinstance(evidence, dict):
        return False, "missing receipt"
    stems = evidence.copy()
    match, reason = compare_source(
        source, stems.pop("source", None), stems.pop("source_sha256", None)
    )
    if not match:
        return False, reason
    if stems.get("separator_sha256") != identity:
        return False, "separator changed"
    if not verified_stems(paths, stems, source["pcm_sha256"], identity):
        return False, "invalid stem evidence"
    return True, reason


def require_short_audio(path: Path) -> None:
    """Reject unknown and long recordings before loading samples into RAM."""
    recovery = "Unknown audio duration. Export a seekable WAV and retry chart-long."
    try:
        info = sf.info(path)
    except (sf.SoundFileError, TypeError, ValueError) as exc:
        raise ValueError(recovery) from exc
    if info.frames <= 0 or info.samplerate <= 0:
        raise ValueError(recovery)
    if info.frames > MAX_SONG_SECONDS * info.samplerate:
        raise ValueError("Use chart-long for audio over ten minutes")


def demucs_files(audio: Path, folder: Path) -> dict[str, str]:
    """Reuse only a complete verified separation and publish its receipt last."""
    import subprocess
    import sys
    from tempfile import TemporaryDirectory

    source = source_record(audio)
    identity = separator_identity()
    receipt = folder / "receipt.json"
    paths = {key: str(folder / f"{key}.wav") for key in STEMS}
    try:
        evidence = json.loads(receipt.read_bytes())
    except (OSError, ValueError):
        evidence = None
    hit, reason = _cache_decision(paths, evidence, source, identity)
    if file_digest(audio) != source["file_sha256"] or (
        hit and separator_identity() != identity
    ):
        raise ValueError("Input or separator changed during cache verification")
    logger.info(
        "Demucs cache %s: %s file=%s pcm=%s",
        "hit" if hit else "miss",
        reason,
        source["file_sha256"],
        source["pcm_sha256"],
    )
    if not hit:
        folder.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=folder) as temp:
            stage = Path(temp)
            subprocess.run(
                [sys.executable, "-m", "src.ml.demucs_runner", str(audio), str(stage)],
                check=True,
            )
            fresh = {key: str(stage / f"{key}.wav") for key in STEMS}
            current = separator_identity()
            if source["pcm_sha256"] != decoded_digest(audio) or (
                identity and identity != current
            ):
                raise ValueError("Input or separator changed during extraction")
            meta = capture_stems(fresh, source["pcm_sha256"], current or "unverified")
            meta.update(source=source, source_sha256=source_binding(source))
            if sf.info(audio).frames != sf.info(fresh["guitar"]).frames:
                raise ValueError("Separated stems have a different timeline")
            staged_receipt = stage / "receipt.json"
            staged_receipt.write_text(json.dumps(meta), encoding="utf-8")
            receipt.unlink(missing_ok=True)
            for key, path in fresh.items():
                Path(path).replace(paths[key])
            if (
                file_digest(audio) != source["file_sha256"]
                or separator_identity() != current
            ):
                raise ValueError("Input or separator changed during publication")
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
