"""Specialist ingest stage helpers."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

from src.pipeline.contracts import AudioInput
from src.pipeline.stages.state import SongState


def _sha256_file(path: Path) -> str:
    """Compute hex SHA-256 digest of a file using streaming reads."""
    import hashlib

    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def ensure_phase_a_work_dir_identity(
    work_dir: Path, mix_wav: Path
) -> dict[str, object]:
    """Invalidate stale Phase-A caches when `mix_44k.wav` changes in a reused work_dir."""
    mix_sha256 = _sha256_file(mix_wav)
    meta_path = work_dir / "phase_a_input_identity.json"
    invalidated: list[str] = []
    previous_sha: str | None = None
    if meta_path.is_file():
        try:
            previous_sha = json.loads(meta_path.read_text(encoding="utf-8")).get(
                "mix_sha256"
            )
        except (OSError, ValueError):
            previous_sha = None
    if previous_sha != mix_sha256:
        for rel in ("roformer_stems", "demucs_stems", "htdemucs_6s", "lead_rhythm_sep"):
            target_dir = work_dir / rel
            if target_dir.is_dir():
                shutil.rmtree(target_dir)
                invalidated.append(rel)
        cand_file = work_dir / "candidates.json"
        if cand_file.is_file():
            cand_file.unlink(missing_ok=True)
            invalidated.append("candidates.json")
        meta_path.write_text(
            json.dumps({"mix_sha256": mix_sha256}, indent=2),
            encoding="utf-8",
        )
    return {
        "mix_sha256": mix_sha256,
        "previous_sha256": previous_sha,
        "invalidated": invalidated,
    }


def check_phase_a_vram_preflight(
    vlm_base_url: str | None = None,
    *,
    min_free_gib: float = 14.0,
) -> dict[str, object]:
    """Verify sufficient free CUDA VRAM before loading Phase-A separation/transcription."""
    try:
        import torch

        if not torch.cuda.is_available():
            return {"checked": False, "ok": True, "reason": "cuda_unavailable"}
        free_bytes, total_bytes = torch.cuda.mem_get_info()
    except Exception as exc:
        return {"checked": False, "ok": True, "reason": f"probe_failed:{exc}"}
    free_gib = round(float(free_bytes) / float(1024**3), 2)
    total_gib = round(float(total_bytes) / float(1024**3), 2)
    ok = free_gib >= float(min_free_gib)
    if not ok:
        print(
            f"[Phase-A VRAM preflight] WARNING: only {free_gib:.2f}/{total_gib:.2f} GiB "
            f"free VRAM (< {min_free_gib:.1f} GiB). Stop any GPU model servers "
            f"({vlm_base_url or 'local VLM'}) "
            "before Phase A."
        )
    return {
        "checked": True,
        "ok": ok,
        "free_gib": free_gib,
        "total_gib": total_gib,
        "min_free_gib": float(min_free_gib),
    }


def discover_cover_artwork(
    audio_path: Path,
    cover_path: Path | None = None,
) -> tuple[str, bytes] | None:
    """Locate and validate a cover image for ``audio_path`` or an explicit ``cover_path``."""
    import io
    import re

    from PIL import Image

    ext_map = {
        ".jpg": ("cover.jpg", "JPEG"),
        ".jpeg": ("cover.jpg", "JPEG"),
        ".png": ("cover.png", "PNG"),
        ".webp": ("cover.webp", "WEBP"),
    }
    candidates: list[Path] = []
    if cover_path is not None:
        candidates.append(Path(cover_path))
    else:
        parent = audio_path.parent
        stem = audio_path.stem
        for ext in (".jpg", ".jpeg", ".png", ".webp"):
            candidates.append(parent / f"{stem}{ext}")
        yt_match = re.search(r"\[([A-Za-z0-9_-]{11})\]", audio_path.name)
        if yt_match:
            vid = yt_match.group(1)
            search_dirs = [
                parent / "thumbnails",
                parent.parent / "thumbnails",
                parent.parent.parent / "thumbnails",
            ]
            for sdir in search_dirs:
                for ext in (".jpg", ".jpeg", ".png", ".webp"):
                    candidates.append(sdir / f"{vid}{ext}")
        folder_roots = [parent]
        if parent.name.lower() in {"audio", "covers", "originals", "songs"}:
            folder_roots.append(parent.parent)
            if parent.parent.name.lower() == "audio":
                folder_roots.append(parent.parent.parent)
        for root in folder_roots:
            for base in ("cover", "thumbnail", "folder"):
                for ext in (".jpg", ".jpeg", ".png", ".webp"):
                    candidates.append(root / f"{base}{ext}")

    for cand in candidates:
        if not cand.is_file():
            continue
        spec = ext_map.get(cand.suffix.lower())
        if spec is None:
            continue
        arcname, expected_fmt = spec
        try:
            raw = cand.read_bytes()
            with Image.open(io.BytesIO(raw)) as img:
                if img.format == expected_fmt:
                    img.verify()
                    return arcname, raw
            with Image.open(io.BytesIO(raw)) as img:
                out_buf = io.BytesIO()
                img.convert("RGB").save(out_buf, format="JPEG", quality=92)
                return "cover.jpg", out_buf.getvalue()
        except Exception:
            if cover_path is not None:
                raise
            continue
    return None


class LocalAudioIngestor:
    """Decode local audio and write the established specialist work mix."""

    name = "local_audio"
    supported_extensions = (".wav", ".mp3", ".flac", ".ogg", ".m4a")

    def prepare(self, source: Path, work_dir: Path) -> AudioInput:
        """Prepare the 44.1 kHz mix and its verified cache identity."""
        work_dir.mkdir(parents=True, exist_ok=True)
        from src.pipeline.stem_cache import require_short_audio

        require_short_audio(source)
        data, orig_sr = sf.read(str(source), dtype="float32", always_2d=True)
        sr = 44100
        if orig_sr != sr:
            left = librosa.resample(data[:, 0], orig_sr=orig_sr, target_sr=sr)
            right = librosa.resample(
                data[:, 1 if data.shape[1] > 1 else 0], orig_sr=orig_sr, target_sr=sr
            )
            data = np.stack([left, right], axis=-1).astype(np.float32)
        mix = work_dir / "mix_44k.wav"
        sf.write(str(mix), data, sr, subtype="FLOAT")
        ensure_phase_a_work_dir_identity(work_dir, mix)
        return AudioInput(source, mix, sr, len(data) / float(sr))


def prepare_audio(state: SongState) -> None:
    """Normalize the input and establish the Phase-A cache identity."""
    ingestor = state.registry.resolve("ingestor", state.config.ingestor)
    audio = ingestor.prepare(state.request.audio_path, state.request.work_dir)
    probe = check_phase_a_vram_preflight(vlm_base_url=state.request.vlm_base_url)
    if probe and (
        probe.get("ok") is False
        or str(probe.get("reason", "")).startswith("probe_failed")
    ):
        raise RuntimeError("Cannot confirm available Phase A accelerator capacity")
    state.audio = audio
    state.data_44k, _ = sf.read(str(audio.mix), dtype="float32", always_2d=True)
    state.duration = audio.duration
    state.mix_wav = audio.mix
    state.sr = audio.sample_rate
