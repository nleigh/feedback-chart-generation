"""Cached, isolated CPU vocal pitch extraction for arrangement decisions."""

from __future__ import annotations

from src.worker_paths import worker_path

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np


def extract_vocal_frames(
    source: Path,
    work_dir: Path,
    *,
    backend: str = "auto",
) -> dict[str, np.ndarray]:
    """Extract or reuse pitch frames bound to audio, extractor, and backend."""
    worker = worker_path("scripts/extract_vocal_melody.py")
    work_dir.mkdir(parents=True, exist_ok=True)
    output = work_dir / "vocal_pitch_frames.npz"
    meta_path = work_dir / "vocal_pitch_identity.json"
    with source.open("rb") as stream:
        audio_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    normalized_backend = backend.strip().lower()
    from importlib.util import find_spec
    from importlib.metadata import version

    if normalized_backend == "auto":
        normalized_backend = "swiftf0" if find_spec("swift_f0") else "pyin"
    identity = {
        "tracker_version": version(
            "swift-f0" if normalized_backend == "swiftf0" else "librosa"
        ),
        "audio_sha256": audio_hash,
        "extractor_sha256": hashlib.sha256(worker.read_bytes()).hexdigest(),
        "backend": normalized_backend,
    }
    cached = json.loads(meta_path.read_text()) if meta_path.is_file() else {}
    valid = (
        output.is_file()
        and cached.get("identity") == identity
        and cached.get("frames_sha256")
        == hashlib.sha256(output.read_bytes()).hexdigest()
    )
    if not valid:
        subprocess.run(
            [
                sys.executable,
                str(worker),
                str(source),
                str(output),
                "--backend",
                normalized_backend,
            ],
            check=True,
            timeout=3600,
            env=dict(
                os.environ, CUDA_VISIBLE_DEVICES="", USE_TF="0", OMP_NUM_THREADS="1"
            ),
        )
        meta_path.write_text(
            json.dumps(
                {
                    "identity": identity,
                    "frames_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    with np.load(output, allow_pickle=False) as loaded:
        return {key: loaded[key] for key in ("t", "f0", "prob", "rms", "voiced")}
