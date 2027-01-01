"""MuScriptor (Kyutai/Mirelo) neural AMT wrapper and Phase-A corroboration dispatcher."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time
from typing import Any
from zipfile import BadZipFile

import numpy as np
import soundfile as sf
import torch
from torch import nn

from src.pipeline.chart_options import (
    DEFAULT_MUSCRIPTOR_SELECTION as DEFAULT_MUSCRIPTOR_SELECTION,
    MUSCRIPTOR_MODEL_CHOICES as MUSCRIPTOR_MODEL_CHOICES,
    SUPPORTED_MUSCRIPTOR_MODELS as SUPPORTED_MUSCRIPTOR_MODELS,
    VALID_CORROBORATORS as VALID_CORROBORATORS,
)
from src.audio.multimodal_stem_fusion import phase_safe_stereo_to_mono
from src.ml.yourmt3_transcriber import (
    GUITAR_GM_PROGRAMS,
    discover_yourmt3_checkpoint,
    is_yourmt3_available,
    transcribe_guitar_with_yourmt3,
    unload_yourmt3_model,
    yourmt3_runtime,
)
from src.config import get_env, resolve_models_dir
from src.models.crnn_contract import file_sha256
from src.utils.midi_timing import normalize_conductor_tempos

DEFAULT_MUSCRIPTOR_MODEL = "large"
DEFAULT_MUSCRIPTOR_LORA = (
    resolve_models_dir() / "muscriptor-finetuned" / "v3_1200" / "model.safetensors"
)
MUSCRIPTOR_LORA_INSTRUMENTS = "clean_electric_guitar,distorted_electric_guitar"
MUSCRIPTOR_GUITAR_INSTRUMENTS = (
    "clean_electric_guitar,distorted_electric_guitar,acoustic_guitar"
)

MUSCRIPTOR_TAP_VERSION = "muscriptor-layer19-tap-v1"
MUSCRIPTOR_TAP_LAYER_INDEX = 18
MUSCRIPTOR_TAP_FRAME_RATE = 100
MUSCRIPTOR_TAP_FEATURE_DIM = 1024
MUSCRIPTOR_TAP_PROJ_DIM = 256
MUSCRIPTOR_TAP_CHUNK_DURATION_SEC = 5.0
MUSCRIPTOR_TAP_SAMPLE_RATE = 16000
FULL_MIX_TRAINING_SOURCES = frozenset(
    {"osu_mania", "full_mix", "rhythm_game_chart", "multi_instrument_mix"}
)


def resolve_muscriptor_model(selection: str) -> tuple[str, bool]:
    """Resolve the local dual-program checkpoint without overriding explicit sizes."""
    if selection in ("auto", "muscriptor_lora"):
        if DEFAULT_MUSCRIPTOR_LORA.is_file():
            return str(DEFAULT_MUSCRIPTOR_LORA), True
        if selection == "muscriptor_lora":
            raise FileNotFoundError(DEFAULT_MUSCRIPTOR_LORA)
        return DEFAULT_MUSCRIPTOR_MODEL, False
    return selection, False


def muscriptor_role_programs(separator_mode: str) -> tuple[int, ...]:
    """Retain both guitar roles only after acoustic lead isolation succeeded."""
    if separator_mode in ("cross_spectral_twin", "dominant_azimuth_channel"):
        return (26, 29)
    return (29,)


def _file_identity(path: Path) -> dict[str, Any]:
    stat = path.stat()
    return {
        "path": str(path.resolve()),
        "size": stat.st_size,
        "sha256": file_sha256(path),
    }


def _uvx_version() -> str:
    version = get_env("MUSCRIPTOR_UVX_VERSION")
    if version and not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", version):
        raise ValueError("MUSCRIPTOR_UVX_VERSION requires an exact X.Y.Z version")
    return version


def _runner_identity() -> dict[str, Any] | None:
    """Disable reuse when the external command's implementation is unresolved."""
    uvx = shutil.which("uvx")
    command = uvx or shutil.which("muscriptor")
    if not command:
        return None
    path = Path(command)
    try:
        wrapper = {
            "dispatcher": file_sha256(__file__),
            "downmix": file_sha256(
                Path(__file__).parents[1] / "audio" / "multimodal_stem_fusion.py"
            ),
            "timing": file_sha256(
                Path(__file__).parents[1] / "utils" / "midi_timing.py"
            ),
        }
        if uvx:
            version = _uvx_version()
            return (
                dict(
                    uvx=_file_identity(path),
                    version=version,
                    backend="cu128",
                    wrapper=wrapper,
                )
                if version
                else None
            )
        root = path.parent.parent
        packages = [
            p for p in root.glob("lib/python*/site-packages/muscriptor") if p.is_dir()
        ]
        windows = root / "Lib/site-packages/muscriptor"
        if windows.is_dir():
            packages.append(windows)
        if len(packages) != 1 or not (packages[0] / "transcription_model.py").is_file():
            return None
        return dict(
            executable=_file_identity(path),
            wrapper=wrapper,
            modules={
                p.relative_to(packages[0]).as_posix(): file_sha256(p)
                for p in packages[0].rglob("*.py")
            },
        )
    except OSError:
        return None


def _model_identity(model: str) -> dict[str, Any] | None:
    def checkpoint(path: Path) -> dict[str, Any]:
        config = path.with_name("config.json")
        return dict(
            _file_identity(path),
            config_sha256=file_sha256(config) if config.is_file() else None,
        )

    direct = Path(model)
    if direct.is_file():
        return checkpoint(direct)
    repo = _hf_cache_root() / f"models--MuScriptor--muscriptor-{model.lower()}"
    ref = repo / "refs" / "main"
    if ref.is_file():
        revision = ref.read_text(encoding="utf-8").strip()
        weights = repo / "snapshots" / revision / "model.safetensors"
        if weights.is_file():
            return dict(checkpoint(weights), revision=revision)
    return None


def _fingerprint(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _read_cache(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_bytes())
        if not isinstance(payload, dict):
            return {}
        expected = payload.pop("payload_sha256", None)
        if expected and expected == _fingerprint(payload):
            return payload
    except (OSError, ValueError, RecursionError):
        pass
    return {}


def _write_cache(path: Path, payload: dict[str, Any]) -> None:
    payload = json.loads(json.dumps(payload))
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as work:
        staged = Path(work) / path.name
        staged.write_text(
            json.dumps(dict(payload, payload_sha256=_fingerprint(payload)), indent=2),
            encoding="utf-8",
        )
        staged.replace(path)


def _read_notes(
    path: Path, identity: dict[str, Any]
) -> tuple[list[dict[str, Any]], dict[str, Any]] | None:
    payload = _read_cache(path)
    notes, meta = payload.get("notes"), payload.get("meta")
    if (
        isinstance(notes, list)
        and isinstance(meta, dict)
        and _fingerprint(meta.get("cache_identity")) == _fingerprint(identity)
    ):
        return notes, dict(meta, cached=True)
    return None


def _audio_identity(audio: str | Path | np.ndarray, rate: int | None) -> dict[str, Any]:
    if isinstance(audio, (str, Path)):
        return _file_identity(Path(audio))
    if rate is None:
        raise ValueError("sample_rate is required when passing a numpy array")
    samples = np.ascontiguousarray(audio, dtype=np.float32)
    return dict(
        rate=rate,
        shape=samples.shape,
        sha256=hashlib.sha256(samples.tobytes()).hexdigest(),
    )


def write_muscriptor_input_midi(
    notes: list[dict[str, Any]], path: Path, *, origin_sec: float = 0.0
) -> Path:
    """Write the selected local-time events for AudioFret or probability fusion."""
    import pretty_midi

    midi = pretty_midi.PrettyMIDI(resolution=1000)
    guitar = pretty_midi.Instrument(program=29)
    for note in notes:
        start = max(0.0, float(note["t"]) - origin_sec)
        guitar.notes.append(
            pretty_midi.Note(
                velocity=int(note.get("velocity", 100)),
                pitch=int(note["midi"]),
                start=start,
                end=start + max(0.03, float(note["d"])),
            )
        )
    midi.instruments.append(guitar)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as work:
        staged = Path(work) / path.name
        midi.write(str(staged))
        staged.replace(path)
    return path


def _hf_cache_root() -> Path:
    env_hub = os.environ.get("HF_HUB_CACHE")
    if env_hub:
        return Path(env_hub)
    env_home = os.environ.get("HF_HOME")
    if env_home:
        return Path(env_home) / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


def _has_hf_token() -> bool:
    if os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN"):
        return True
    hf_home = Path(
        os.environ.get("HF_HOME") or (Path.home() / ".cache" / "huggingface")
    )
    token_path = hf_home / "token"
    try:
        return token_path.is_file() and bool(
            token_path.read_text(encoding="utf-8").strip()
        )
    except OSError:
        return False


def has_cached_muscriptor_weights(model: str = DEFAULT_MUSCRIPTOR_MODEL) -> bool:
    """Return True if the requested MuScriptor checkpoint is cached locally on disk."""
    direct = Path(model)
    if direct.is_file():
        return True
    model_key = str(model).strip().lower()
    hf_repo_dir = _hf_cache_root() / f"models--MuScriptor--muscriptor-{model_key}"
    if hf_repo_dir.is_dir():
        for snap in (hf_repo_dir / "snapshots").glob("*"):
            if (snap / "model.safetensors").is_file():
                return True
        if any(hf_repo_dir.rglob("*.safetensors")):
            return True
    muscriptor_cache = Path.home() / ".cache" / "muscriptor"
    if muscriptor_cache.is_dir():
        if any(muscriptor_cache.rglob(f"*{model_key}*.safetensors")):
            return True
    return False


def is_muscriptor_available(
    model: str = DEFAULT_MUSCRIPTOR_MODEL,
    *,
    require_cached_or_token: bool = True,
) -> bool:
    """Return True if the MuScriptor CLI (`uvx` or `muscriptor`) is runnable."""
    has_runner = bool(shutil.which("uvx") or shutil.which("muscriptor"))
    if not has_runner:
        return False
    if not require_cached_or_token:
        return True
    return has_cached_muscriptor_weights(model) or _has_hf_token()


def build_muscriptor_command(
    audio_path: Path,
    out_midi: Path,
    *,
    model: str = DEFAULT_MUSCRIPTOR_MODEL,
    dtype: str = "bfloat16",
    device: str = "cuda",
    instruments: str | None = MUSCRIPTOR_GUITAR_INSTRUMENTS,
    beam_size: int = 1,
    torch_backend: str = "cu128",
) -> list[str]:
    """Build the subprocess command invoking `muscriptor transcribe`."""
    uvx_exe = shutil.which("uvx")
    if uvx_exe:
        cmd = [uvx_exe, f"--torch-backend={torch_backend}", "muscriptor", "transcribe"]
        if version := _uvx_version():
            cmd[2:2] = ["--from", f"muscriptor=={version}"]
    else:
        muscriptor_exe = shutil.which("muscriptor")
        if not muscriptor_exe:
            raise FileNotFoundError("Neither `uvx` nor `muscriptor` was found on PATH.")
        cmd = [muscriptor_exe, "transcribe"]

    cmd.extend(
        [
            str(audio_path),
            "--output",
            str(out_midi),
            "--format",
            "midi",
            "--model",
            str(model),
            "--device",
            str(device),
            "--dtype",
            str(dtype),
            "--detect-tempo",
            "false",
        ]
    )
    if int(beam_size) > 1:
        cmd.extend(["--beam-size", str(int(beam_size))])
    if instruments:
        cmd.extend(["--instruments", str(instruments)])
    return cmd


def _deduplicate_muscriptor_notes(
    notes: list[dict[str, Any]],
    *,
    onset_tol_sec: float = 0.035,
) -> list[dict[str, Any]]:
    ordered = sorted(
        notes,
        key=lambda n: (
            float(n["t"]),
            int(n["midi"]),
            -int(int(n.get("program", -1)) in GUITAR_GM_PROGRAMS),
            -float(n["d"]),
        ),
    )
    deduped: list[dict[str, Any]] = []
    for note in ordered:
        matched_idx: int | None = None
        for idx in range(len(deduped) - 1, -1, -1):
            prev = deduped[idx]
            if float(note["t"]) - float(prev["t"]) > onset_tol_sec:
                break
            if int(prev["midi"]) == int(note["midi"]):
                matched_idx = idx
                break
        if matched_idx is None:
            deduped.append(dict(note))
        else:
            prev = deduped[matched_idx]
            prev["d"] = round(max(float(prev["d"]), float(note["d"])), 4)
            prev["strength"] = round(
                max(float(prev["strength"]), float(note["strength"])), 3
            )
            if (
                int(note.get("program", -1)) in GUITAR_GM_PROGRAMS
                and int(prev.get("program", -1)) not in GUITAR_GM_PROGRAMS
            ):
                prev["program"] = int(note["program"])
                prev["instrument_name"] = str(note.get("instrument_name", ""))
    return deduped


def parse_muscriptor_midi_notes(
    midi_path: str | Path,
    *,
    origin_sec: float = 0.0,
    guitar_programs_only: bool = False,
    min_pitch: int = 36,
    max_pitch: int = 88,
    min_duration_sec: float = 0.03,
    allowed_programs: tuple[int, ...] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Parse non-drum notes from a MuScriptor MIDI file into normalized note dicts."""
    import pretty_midi

    payload = normalize_conductor_tempos(Path(midi_path).read_bytes())
    pm = pretty_midi.PrettyMIDI(BytesIO(payload))
    program_counts: dict[str, int] = {}
    extracted: list[dict[str, Any]] = []
    for inst in pm.instruments:
        label = f"{inst.program}:{inst.name or 'unknown'}"
        program_counts[label] = program_counts.get(label, 0) + len(inst.notes)
        if inst.is_drum:
            continue
        prog = int(inst.program)
        if allowed_programs is not None and prog not in allowed_programs:
            continue
        if guitar_programs_only and prog not in GUITAR_GM_PROGRAMS:
            continue
        for note in inst.notes:
            pitch = int(note.pitch)
            if pitch < min_pitch or pitch > max_pitch:
                continue
            dur = max(min_duration_sec, float(note.end) - float(note.start))
            vel = max(1, min(127, int(note.velocity)))
            base_strength = 0.90 if prog in GUITAR_GM_PROGRAMS else 0.78
            extracted.append(
                {
                    "t": round(float(note.start) + float(origin_sec), 4),
                    "d": round(dur, 4),
                    "midi": pitch,
                    "velocity": vel,
                    "strength": round(base_strength * (0.70 + 0.30 * (vel / 127.0)), 3),
                    "program": prog,
                    "instrument_name": str(inst.name or ""),
                    "source": "muscriptor",
                }
            )
    return _deduplicate_muscriptor_notes(extracted), program_counts


def transcribe_guitar_with_muscriptor(
    audio_or_path: str | Path | np.ndarray,
    *,
    sample_rate: int | None = None,
    origin_sec: float = 0.0,
    model: str = DEFAULT_MUSCRIPTOR_MODEL,
    dtype: str = "bfloat16",
    device: str = "cuda",
    guitar_only: bool = True,
    beam_size: int = 1,
    phase_safe: bool = True,
    cache_midi: Path | None = None,
    force: bool = False,
    min_pitch: int = 36,
    max_pitch: int = 88,
    min_duration_sec: float = 0.03,
    timeout_sec: float = 900.0,
    instruments: str | None = None,
    allowed_programs: tuple[int, ...] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Transcribe a guitar stem in an isolated MuScriptor subprocess and return notes.

    Running MuScriptor in a short-lived subprocess guarantees full CUDA VRAM release
    upon completion so it never overlaps with TART Stage-1/AudioFret or VLM phases.
    """
    if instruments is None and guitar_only:
        instruments = MUSCRIPTOR_GUITAR_INSTRUMENTS

    source_path = (
        Path(audio_or_path)
        if cache_midi and phase_safe and isinstance(audio_or_path, (str, Path))
        else None
    )
    if source_path:
        from src.pipeline.stem_cache import source_record

        source = source_record(source_path)

    def request_key() -> str | None:
        weights = _model_identity(model)
        runner = _runner_identity()
        if not weights or not runner:
            return None
        if source_path and file_sha256(source_path) != source["file_sha256"]:
            raise ValueError("MuScriptor input changed during transcription or reuse")
        return _fingerprint(
            dict(
                version=3,
                runner=runner,
                audio=(
                    {k: v for k, v in source.items() if k != "file_sha256"}
                    if source_path
                    else _audio_identity(audio_or_path, sample_rate)
                ),
                model=str(model),
                weights=weights,
                phase_safe=phase_safe,
                dtype=dtype,
                device=device,
                instruments=instruments,
                beam_size=beam_size,
            )
        )

    receipt = (
        cache_midi.with_suffix(cache_midi.suffix + ".receipt.json")
        if cache_midi
        else None
    )
    key = request_key() if receipt else None
    saved = _read_cache(receipt) if receipt and key and not force else {}
    if (
        cache_midi is not None
        and key
        and saved.get("request_sha256") == key
        and cache_midi.is_file()
        and file_sha256(cache_midi) == saved.get("midi_sha256")
    ):
        notes, program_counts = parse_muscriptor_midi_notes(
            cache_midi,
            origin_sec=origin_sec,
            guitar_programs_only=guitar_only,
            min_pitch=min_pitch,
            max_pitch=max_pitch,
            min_duration_sec=min_duration_sec,
            allowed_programs=allowed_programs,
        )
        if request_key() != key or file_sha256(cache_midi) != saved["midi_sha256"]:
            raise ValueError("MuScriptor MIDI changed during cache read")
        return notes, {
            "enabled": True,
            "backend": f"muscriptor_{model}",
            "model": str(model),
            "dtype": str(dtype),
            "device": str(device),
            "guitar_only": bool(guitar_only),
            "cached": True,
            "raw_source_file_sha256": saved.get("raw_source_file_sha256"),
            "elapsed_sec": 0.0,
            "midi_path": str(cache_midi),
            "midi_sha256": saved["midi_sha256"],
            "program_counts": program_counts,
            "note_count": len(notes),
        }

    with tempfile.TemporaryDirectory(prefix="muscriptor_phase_a_") as tmp_str:
        tmp_dir = Path(tmp_str)
        mono_report: dict[str, Any] = {"mode": "passthrough"}

        if isinstance(audio_or_path, (str, Path)):
            src_path = Path(audio_or_path)
            if phase_safe:
                raw_audio, sr = sf.read(str(src_path), dtype="float32")
                mono, mono_report = phase_safe_stereo_to_mono(
                    raw_audio, sample_rate=int(sr)
                )
                input_wav = tmp_dir / "phase_safe_input.wav"
                sf.write(str(input_wav), mono, int(sr), subtype="FLOAT")
            else:
                input_wav = src_path
        else:
            if sample_rate is None:
                raise ValueError("sample_rate is required when passing a numpy array")
            raw_audio = np.asarray(audio_or_path, dtype=np.float32)
            if phase_safe:
                mono, mono_report = phase_safe_stereo_to_mono(
                    raw_audio, sample_rate=int(sample_rate)
                )
            elif raw_audio.ndim > 1:
                mono = np.mean(raw_audio, axis=-1, dtype=np.float32)
                mono_report = {"mode": "mean_mono"}
            else:
                mono = raw_audio.astype(np.float32, copy=False)
                mono_report = {"mode": "already_mono"}
            input_wav = tmp_dir / "array_input.wav"
            sf.write(str(input_wav), mono, int(sample_rate), subtype="FLOAT")

        out_midi = tmp_dir / "muscriptor_out.mid"

        cmd = build_muscriptor_command(
            input_wav,
            out_midi,
            model=model,
            dtype=dtype,
            device=device,
            instruments=instruments,
            beam_size=beam_size,
        )
        env = dict(os.environ)
        env.setdefault("PYTHONUTF8", "1")
        t0 = time.perf_counter()
        proc = subprocess.run(
            cmd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=timeout_sec,
        )
        elapsed = time.perf_counter() - t0
        if proc.returncode != 0 or not out_midi.is_file():
            tail = "\n".join((proc.stdout or "").splitlines()[-25:])
            hint = ""
            low = tail.lower()
            if "401" in low or "403" in low or "gated" in low or "unauthorized" in low:
                hint = (
                    f"\n[HF GATE] Accept the license at "
                    f"https://huggingface.co/MuScriptor/muscriptor-{model} "
                    f"and verify HF_TOKEN / `uvx hf auth login`."
                )
            raise RuntimeError(
                f"MuScriptor failed (rc={proc.returncode}):\n{tail}{hint}"
            )

        notes, program_counts = parse_muscriptor_midi_notes(
            out_midi,
            origin_sec=origin_sec,
            guitar_programs_only=guitar_only,
            min_pitch=min_pitch,
            max_pitch=max_pitch,
            min_duration_sec=min_duration_sec,
            allowed_programs=allowed_programs,
        )
        midi_sha = file_sha256(out_midi)
        if cache_midi is not None and receipt is not None:
            if key and request_key() != key:
                raise ValueError(
                    "MuScriptor input, runner or weights changed during transcription"
                )
            cache_midi.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=cache_midi.parent) as folder:
                staged = Path(folder) / cache_midi.name
                shutil.copyfile(out_midi, staged)
                if file_sha256(staged) != midi_sha:
                    raise ValueError("MuScriptor MIDI changed during publication")
                staged.replace(cache_midi)
            _write_cache(
                receipt,
                dict(
                    request_sha256=key,
                    midi_sha256=midi_sha,
                    raw_source_file_sha256=source["file_sha256"]
                    if source_path
                    else None,
                ),
            )

    return notes, {
        "enabled": True,
        "backend": f"muscriptor_{model}",
        "model": str(model),
        "dtype": str(dtype),
        "device": str(device),
        "guitar_only": bool(guitar_only),
        "cached": False,
        "raw_source_file_sha256": source["file_sha256"] if source_path else None,
        "elapsed_sec": round(elapsed, 2),
        "mono_report": mono_report,
        "midi_path": str(cache_midi) if cache_midi is not None else None,
        "midi_sha256": midi_sha,
        "program_counts": program_counts,
        "note_count": len(notes),
    }


def build_corroboration_rolls(
    notes: list[dict[str, Any]],
    n_frames: int,
    *,
    fps: int = 100,
    begin_note: int = 21,
    classes_num: int = 88,
    onset_radius_frames: int = 4,
) -> tuple[np.ndarray, np.ndarray]:
    """Rasterize corroboration note events onto 100 Hz Stage-1 onset and frame grids.

    Args:
        notes: Decoded note dicts containing ``t`` (seconds), ``d`` (seconds),
            and ``midi`` (int).
        n_frames: Total number of Stage-1 frames along axis 0.
        fps: Stage-1 frame rate in Hz (default 100).
        begin_note: Lowest MIDI note index for the 88-key roll (default 21, A0).
        classes_num: Number of pitch classes (default 88).
        onset_radius_frames: Symmetric half-width in frames for triangular onset
            support around each corroborating onset (default 4 = +/-40 ms).

    Returns:
        Tuple ``(onset_roll, frame_roll)`` of ``float32`` arrays shaped
        ``(n_frames, classes_num)``.
    """
    onset_roll = np.zeros((int(n_frames), int(classes_num)), dtype=np.float32)
    frame_roll = np.zeros((int(n_frames), int(classes_num)), dtype=np.float32)
    if n_frames <= 0 or not notes:
        return onset_roll, frame_roll

    radius = max(1, int(onset_radius_frames))
    for note in notes:
        p_idx = int(note["midi"]) - int(begin_note)
        if not (0 <= p_idx < int(classes_num)):
            continue
        t0 = float(note["t"])
        dur = max(0.04, float(note.get("d", 0.1)))
        f0 = int(round(t0 * fps))
        f1 = int(round((t0 + dur) * fps))
        a = max(0, f0 - radius)
        b = min(int(n_frames), f0 + radius + 1)
        if b > a:
            frames = np.arange(a, b, dtype=np.float32)
            tri = np.clip(
                1.0 - np.abs(frames - float(f0)) / float(radius + 1),
                0.25,
                1.0,
            )
            onset_roll[a:b, p_idx] = np.maximum(onset_roll[a:b, p_idx], tri)
        fa = max(0, f0 - 1)
        fb = min(int(n_frames), max(fa + 4, f1 + 2))
        if fb > fa:
            frame_roll[fa:fb, p_idx] = 1.0
    return onset_roll, frame_roll


def fuse_stage1_probs_with_corroboration(
    output_dict: dict[str, np.ndarray],
    corroboration_notes: list[dict[str, Any]],
    *,
    fps: int = 100,
    begin_note: int = 21,
    onset_radius_frames: int = 4,
    boost_logit: float = 0.55,
    damp_logit: float = 0.45,
    frame_boost: float = 0.12,
    min_stage1_onset_for_boost: float = 0.14,
    min_stage1_frame_for_boost: float = 0.05,
) -> dict[str, np.ndarray]:
    """Apply Bayesian log-odds fusion between Stage-1 probability rolls and MuScriptor.

    Boosts Stage-1 onset logits where both MuScriptor and fine-tuned Stage-1
    exhibit non-trivial evidence (``reg_onset_output >= min_stage1_onset_for_boost``),
    and gently damps uncorroborated Stage-1 onset logits to suppress harmonic/bleed
    false positives before RegressionPostProcessor and Stage-3 AudioFret decoding.
    """
    if not corroboration_notes or "reg_onset_output" not in output_dict:
        return output_dict

    reg_on = np.asarray(output_dict["reg_onset_output"], dtype=np.float32)
    n_frames, classes_num = reg_on.shape
    ms_onset, ms_frame = build_corroboration_rolls(
        corroboration_notes,
        n_frames,
        fps=fps,
        begin_note=begin_note,
        classes_num=classes_num,
        onset_radius_frames=onset_radius_frames,
    )

    eps = 1e-5
    on_clip = np.clip(reg_on, eps, 1.0 - eps)
    logit_on = np.log(on_clip / (1.0 - on_clip))

    agreed = ms_onset > 0.0
    boost_mask = agreed & (reg_on >= float(min_stage1_onset_for_boost))
    logit_fused = logit_on.copy()
    if boost_logit != 0.0:
        logit_fused[boost_mask] = (
            logit_on[boost_mask] + float(boost_logit) * ms_onset[boost_mask]
        )
    if damp_logit != 0.0:
        logit_fused[~agreed] = logit_on[~agreed] - float(damp_logit)
    on_fused = (1.0 / (1.0 + np.exp(-logit_fused))).astype(
        output_dict["reg_onset_output"].dtype, copy=False
    )

    fused = dict(output_dict)
    fused["reg_onset_output"] = on_fused
    if "frame_output" in output_dict and frame_boost != 0.0:
        fr = np.asarray(output_dict["frame_output"], dtype=np.float32)
        fr_fused = np.clip(
            fr
            + float(frame_boost) * ms_frame * (fr >= float(min_stage1_frame_for_boost)),
            0.0,
            1.0,
        ).astype(output_dict["frame_output"].dtype, copy=False)
        fused["frame_output"] = fr_fused
    return fused


def fuse_stage1_probs_with_midi(
    output_dict: dict[str, np.ndarray],
    midi_path: str | Path,
    *,
    fps: int = 100,
    guitar_programs_only: bool = True,
    boost_logit: float = 0.55,
    damp_logit: float = 0.45,
    frame_boost: float = 0.12,
    min_stage1_onset_for_boost: float = 0.14,
) -> tuple[dict[str, np.ndarray], int]:
    """Load corroborating MIDI notes and fuse them into a Stage-1 probability dict."""
    notes, _ = parse_muscriptor_midi_notes(
        midi_path, origin_sec=0.0, guitar_programs_only=guitar_programs_only
    )
    if not notes:
        return output_dict, 0
    fused = fuse_stage1_probs_with_corroboration(
        output_dict,
        notes,
        fps=fps,
        boost_logit=boost_logit,
        damp_logit=damp_logit,
        frame_boost=frame_boost,
        min_stage1_onset_for_boost=min_stage1_onset_for_boost,
    )
    return fused, len(notes)


def transcribe_guitar_corroboration(
    wav_path: str | Path,
    *,
    corroborator: str = "auto",
    muscriptor_model: str = DEFAULT_MUSCRIPTOR_SELECTION,
    model_checkpoint: Path | None = None,
    separator_mode: str = "off",
    origin_sec: float = 0.0,
    cache_dir: Path | None = None,
    guitar_only: bool = True,
    dtype: str = "bfloat16",
    device: str = "cuda",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run Phase-A guitar corroboration with MuScriptor-first auto fallback to YourMT3+.

    Args:
        wav_path: Path to the isolated guitar (or lead-separated) stem WAV.
        corroborator: Backend selector: ``"auto"``, ``"muscriptor"``, ``"yourmt3"``,
            or ``"off"``.
        muscriptor_model: ``auto``, ``muscriptor_lora``, or explicit zero-shot size.
        model_checkpoint: Explicit merged LoRA weights for the MuScriptor route.
        separator_mode: Actual acoustic lead separation result, not the requested mode.
        origin_sec: Timestamp offset added to decoded note onsets.
        cache_dir: Optional working directory for persistent JSON/MIDI caching.
        guitar_only: Constrain MuScriptor decoding to guitar instrument groups.
        dtype: Torch compute dtype for MuScriptor (default ``"bfloat16"``).
        device: Target compute device for MuScriptor (default ``"cuda"``).

    Returns:
        Tuple of ``(notes, meta)`` where each note has ``t``, ``d``, ``midi``,
        ``strength``, and ``source``.
    """
    mode = str(corroborator).strip().lower()
    if mode not in VALID_CORROBORATORS:
        raise ValueError(
            f"Unsupported corroborator '{corroborator}'. Expected one of {VALID_CORROBORATORS}."
        )
    if mode == "off":
        return [], {"enabled": False, "backend": "off", "note_count": 0}

    muscriptor_error: str | None = None
    if mode in ("auto", "muscriptor"):
        model, is_lora = (
            (str(model_checkpoint), True)
            if model_checkpoint is not None
            else resolve_muscriptor_model(muscriptor_model)
        )
        programs = muscriptor_role_programs(separator_mode) if is_lora else None
        if is_muscriptor_available(model):
            from src.pipeline.stem_cache import (
                compare_source,
                source_binding,
                source_record,
            )

            source = source_record(Path(wav_path))
            identity = {
                "version": 6,
                "runner": _runner_identity(),
                "audio": {k: v for k, v in source.items() if k != "file_sha256"},
                "model": _model_identity(model),
                "selection": model,
                "programs": programs,
                "separator_mode": separator_mode,
                "origin_sec": origin_sec,
                "guitar_only": guitar_only,
                "dtype": dtype,
                "device": device,
            }
            cache_key = hashlib.sha256(
                json.dumps(identity, sort_keys=True).encode()
            ).hexdigest()[:20]
            model_label = "lora" if is_lora else Path(model).stem
            cache_name = f"muscriptor_{model_label}_{cache_key}"
            json_cache = (
                cache_dir / f"{cache_name}_notes.json"
                if cache_dir is not None
                else None
            )
            midi_cache = (
                cache_dir / f"{cache_name}.mid" if cache_dir is not None else None
            )
            if json_cache is not None and (
                not identity["model"] or not identity["runner"]
            ):
                json_cache = None
            if json_cache and (hit := _read_notes(json_cache, identity)):
                notes, meta = hit
                compatible, reason = compare_source(
                    source, meta.get("source"), meta.get("source_sha256")
                )
                selected = (
                    json_cache.with_name(f"{cache_name}_selected.mid")
                    if is_lora
                    else midi_cache
                )
                if (
                    compatible
                    and selected is not None
                    and str(selected) == meta.get("midi_path")
                    and selected.is_file()
                    and file_sha256(selected) == meta.get("midi_sha256")
                    and identity["runner"] == _runner_identity()
                    and identity["model"] == _model_identity(model)
                    and (
                        not is_lora
                        or (
                            midi_cache is not None
                            and midi_cache.is_file()
                            and file_sha256(midi_cache) == meta.get("raw_midi_sha256")
                        )
                    )
                ):
                    if file_sha256(Path(wav_path)) != source["file_sha256"]:
                        raise ValueError("MuScriptor input changed during cache read")
                    meta.update(
                        request_file_sha256=source["file_sha256"],
                        request_path=str(Path(wav_path).resolve()),
                        cache_reason=reason,
                    )
                    return notes, meta
            try:
                notes, meta = transcribe_guitar_with_muscriptor(
                    wav_path,
                    origin_sec=origin_sec,
                    model=model,
                    dtype=dtype,
                    device=device,
                    guitar_only=guitar_only,
                    cache_midi=midi_cache,
                    instruments=MUSCRIPTOR_LORA_INSTRUMENTS if is_lora else None,
                    allowed_programs=programs,
                )
                meta.update(
                    model=model,
                    backend="muscriptor_lora"
                    if is_lora
                    else f"muscriptor_{model_label}",
                    role_programs=list(programs) if programs is not None else None,
                    separator_mode=separator_mode,
                    cache_identity=identity,
                    source=source,
                    source_sha256=source_binding(source),
                    request_file_sha256=source["file_sha256"],
                    request_path=str(Path(wav_path).resolve()),
                    cache_reason="miss" if json_cache else "reuse disabled",
                )
                if is_lora:
                    for note in notes:
                        note["source"] = "muscriptor_lora"
                        note["strength"] = 0.90
                    if cache_dir is not None:
                        selected_midi = write_muscriptor_input_midi(
                            notes,
                            cache_dir / f"{cache_name}_selected.mid",
                            origin_sec=origin_sec,
                        )
                        meta["raw_midi_sha256"] = meta.get("midi_sha256")
                        meta["midi_path"] = str(selected_midi)
                        meta["midi_sha256"] = file_sha256(selected_midi)
                if json_cache is not None:
                    if (
                        identity["runner"] != _runner_identity()
                        or identity["model"] != _model_identity(model)
                        or source["file_sha256"] != file_sha256(Path(wav_path))
                    ):
                        raise ValueError(
                            "MuScriptor cache inputs changed during transcription"
                        )
                    _write_cache(json_cache, dict(notes=notes, meta=meta))
                return notes, meta
            except Exception as exc:
                if mode == "muscriptor":
                    raise
                muscriptor_error = str(exc)
        elif mode == "muscriptor":
            raise RuntimeError(
                f"MuScriptor ('{muscriptor_model}') is not available on this machine."
            )

    checkpoint = discover_yourmt3_checkpoint() if mode in ("auto", "yourmt3") else None
    if checkpoint is not None and is_yourmt3_available(checkpoint):
        from src.pipeline.stem_cache import (
            compare_source,
            source_binding,
            source_record,
        )

        source = source_record(Path(wav_path))
        runtime = yourmt3_runtime()
        identity = {
            "version": 2,
            "audio": {k: v for k, v in source.items() if k != "file_sha256"},
            "model": _file_identity(checkpoint),
            "checkpoint_name": str(checkpoint.absolute()),
            "runtime": runtime,
            "separator_mode": separator_mode,
            "phase_safe": True,
            "guitar_programs_only": False,
            "origin_sec": origin_sec,
        }

        def verify_request() -> None:
            if (
                runtime != yourmt3_runtime()
                or identity["model"] != _file_identity(checkpoint)
                or source["file_sha256"] != file_sha256(wav_path)
            ):
                raise ValueError(
                    "YourMT3+ inputs changed during transcription or reuse"
                )

        key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[
            :20
        ]
        ymt_cache = (
            cache_dir / f"yourmt3_{key}_notes.json"
            if cache_dir is not None and runtime
            else None
        )
        if ymt_cache and (hit := _read_notes(ymt_cache, identity)):
            notes, meta = hit
            compatible, reason = compare_source(
                source, meta.get("source"), meta.get("source_sha256")
            )
            if compatible:
                verify_request()
                meta.update(
                    enabled=True,
                    cache_reason=reason,
                    request_file_sha256=source["file_sha256"],
                )
                meta.pop("muscriptor_fallback_reason", None)
                if muscriptor_error:
                    meta["muscriptor_fallback_reason"] = muscriptor_error
                return notes, meta
        try:
            ymt_notes, ymt_meta = transcribe_guitar_with_yourmt3(
                wav_path,
                origin_sec=origin_sec,
                checkpoint_path=checkpoint,
                guitar_programs_only=False,
            )
        finally:
            unload_yourmt3_model()
        verify_request()
        ymt_meta = dict(
            ymt_meta,
            enabled=True,
            cached=False,
            cache_identity=identity,
            source=source,
            source_sha256=source_binding(source),
            request_file_sha256=source["file_sha256"],
            cache_reason="miss" if ymt_cache else "reuse disabled",
        )
        if ymt_cache is not None:
            _write_cache(ymt_cache, dict(notes=ymt_notes, meta=ymt_meta))
        if muscriptor_error:
            ymt_meta["muscriptor_fallback_reason"] = muscriptor_error
        return ymt_notes, ymt_meta

    return [], {
        "enabled": False,
        "backend": "unavailable",
        "note_count": 0,
        "muscriptor_fallback_reason": muscriptor_error,
    }


def assert_isolated_training_source(source_kind: str) -> None:
    """Enforce the ``2610.14955`` negative-transfer guardrail on training sources.

    Downstream heads conditioned on MuScriptor Layer-19 latents must train on
    isolated/guitar-specific annotations only; full-mix multi-instrument
    rhythm-game charts (``osu! mania``) cause documented negative transfer.

    Args:
        source_kind: Dataset provenance label for a fusion training run.

    Raises:
        ValueError: If ``source_kind`` names a full-mix or rhythm-game source.
    """
    if str(source_kind).strip().lower() in FULL_MIX_TRAINING_SOURCES:
        raise ValueError(
            f"Refusing full-mix training source '{source_kind}' for Layer-19 "
            "latent fusion (arXiv:2610.14955 negative-transfer guardrail); "
            "train on isolated/guitar-specific annotations only"
        )


def resolve_encoder_block(model: nn.Module, layer_index: int) -> nn.Module:
    """Return the 0-indexed encoder block behind frozen MuScriptor Layer 19.

    MuScriptor-Large exposes its 24 encoder blocks as
    ``model.transformer.layers``; ``layer_index=18`` (0-indexed) is Layer 19
    of 24, the probe point validated by ``2610.14955``.

    Args:
        model: Loaded MuScriptor (or structurally identical mock) module.
        layer_index: 0-indexed encoder block position.

    Returns:
        The resolved ``nn.Module`` encoder block.

    Raises:
        ValueError: If the model exposes no transformer layers or the index
            is outside the block range.
    """
    if int(layer_index) < 0:
        raise ValueError(f"layer_index must be 0-indexed, got {layer_index}")
    transformer = getattr(model, "transformer", None)
    if transformer is None:
        transformer = model
    layers = getattr(transformer, "layers", None)
    if layers is None:
        raise ValueError("Model exposes no `transformer.layers` encoder stack to tap")
    if int(layer_index) >= len(layers):
        raise ValueError(
            f"layer_index {layer_index} outside the {len(layers)} encoder blocks"
        )
    return layers[int(layer_index)]


def capture_encoder_block_features(
    model: nn.Module,
    run_forward: Callable[[], Any],
    layer_index: int = MUSCRIPTOR_TAP_LAYER_INDEX,
    *,
    channels_first: bool = False,
) -> np.ndarray:
    """Capture one encoder block's output from an existing forward pass.

    Registers a temporary PyTorch forward hook on encoder block ``layer_index``
    (0-indexed; 18 = Layer 19 of 24), invokes ``run_forward`` — which must
    trigger the model's *existing* forward so no extra encoder passes occur —
    and returns the captured activations as a ``(T, D)`` float32 array. The
    hook handle is always removed in a ``finally`` block, even when the
    forward raises.

    Args:
        model: Loaded MuScriptor (or mock) module exposing ``transformer.layers``.
        run_forward: Zero-argument callable executing the existing forward pass.
        layer_index: 0-indexed encoder block to tap.

    Returns:
        Captured block output ``output[0]`` detached to CPU float32.

    Raises:
        RuntimeError: If the forward pass produced no hook capture.
        ValueError: If the block cannot be resolved.
    """
    block = resolve_encoder_block(model, layer_index)
    captured: list[torch.Tensor] = []

    def _capture_hook(_module: nn.Module, _inputs: Any, output: Any) -> None:
        tensor = (
            output[0]
            if isinstance(output, tuple)
            and output
            and isinstance(output[0], torch.Tensor)
            else output
        )
        if isinstance(tensor, torch.Tensor):
            captured.append(tensor.detach())

    handle = block.register_forward_hook(_capture_hook)
    try:
        run_forward()
    finally:
        handle.remove()
    if not captured:
        raise RuntimeError(
            f"Forward hook on encoder block {layer_index} captured nothing"
        )
    output = captured[0]
    if output.dim() == 3:
        output = output[0]
    if channels_first and output.dim() == 2:
        output = output.transpose(0, 1)
    return output.detach().cpu().numpy().astype(np.float32, copy=False)


def stitch_muscriptor_windows(
    windows: list[np.ndarray],
    *,
    advance_frames: int,
    total_frames: int | None = None,
) -> np.ndarray:
    """Stitch per-window frame features onto one continuous 100 Hz timeline.

    MuScriptor encodes 5.0 s windows at 100 Hz producing ``advance + 1``
    frames (501 per 500-frame advance), so consecutive windows overlap by one
    boundary frame. The first window is kept whole; every later window drops
    its leading ``max(0, n_frames - advance_frames)`` duplicate frames. The
    result is trimmed to ``total_frames`` when supplied.

    Args:
        windows: Per-window ``(T_w, D)`` float arrays in chronological order.
        advance_frames: Frame advance between consecutive window starts.
        total_frames: Optional exact output length (trim).

    Returns:
        Stitched ``(T, D)`` float32 array.

    Raises:
        ValueError: If windows are empty or disagree on feature dimension.
    """
    if not windows:
        raise ValueError("Cannot stitch an empty window list")
    feature_dim = int(windows[0].shape[1]) if windows[0].ndim == 2 else -1
    parts: list[np.ndarray] = [windows[0]]
    for window in windows[1:]:
        if window.ndim != 2 or int(window.shape[1]) != feature_dim:
            raise ValueError("All windows must share one feature dimension")
        overlap = max(0, int(window.shape[0]) - int(advance_frames))
        parts.append(window[overlap:])
    stitched = np.concatenate(parts, axis=0).astype(np.float32, copy=False)
    if total_frames is not None and stitched.shape[0] > int(total_frames):
        stitched = stitched[: int(total_frames)]
    return stitched


def project_muscriptor_latents(
    features: np.ndarray,
    project_dim: int = MUSCRIPTOR_TAP_PROJ_DIM,
    *,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministically linear-project Layer-19 frames for disk caching.

    Uses a seeded Johnson–Lindenstrauss Gaussian projection so the same cache
    key always reproduces identical 256-D storage; replace with PCA if the
    storage budget ever demands orthogonal components.

    Args:
        features: ``(T, D)`` float features (float16 accepted).
        project_dim: Target dimensionality (default 256).
        seed: Deterministic projection seed derived from the cache key.

    Returns:
        ``(projected, matrix)`` where ``projected`` is ``(T, project_dim)``
        float16 and ``matrix`` is the ``(D, project_dim)`` float32 projection.
    """
    if int(project_dim) <= 0:
        raise ValueError(f"project_dim must be positive, got {project_dim}")
    feat = np.asarray(features)
    if feat.ndim != 2:
        raise ValueError("Expected (T, D) features to project")
    rng = np.random.default_rng(int(seed))
    matrix = (
        rng.standard_normal((feat.shape[1], int(project_dim)))
        / np.sqrt(float(feat.shape[1]))
    ).astype(np.float32)
    projected = (feat.astype(np.float32) @ matrix).astype(np.float16)
    return projected, matrix


def tap_cache_key(
    audio_sha256: str,
    model_sha256: str,
    layer_index: int,
    frame_rate: int,
    chunk_duration_sec: float,
    sample_rate: int,
    project_dim: int | None,
) -> dict[str, Any]:
    """Build the SHA-256 cache identity for one Layer-19 tap artifact."""
    return {
        "version": MUSCRIPTOR_TAP_VERSION,
        "audio_sha256": audio_sha256,
        "model_sha256": model_sha256,
        "layer_index": int(layer_index),
        "frame_rate": int(frame_rate),
        "chunk_duration_sec": float(chunk_duration_sec),
        "sample_rate": int(sample_rate),
        "project_dim": int(project_dim) if project_dim is not None else None,
    }


_tap_cache_key = tap_cache_key


def _tap_state(model: nn.Module) -> str | None:
    state = model.state_dict()
    if not state:
        return None
    digest = hashlib.sha256(type(model).__qualname__.encode())
    for name, tensor in sorted(state.items()):
        digest.update(
            json.dumps([name, list(tensor.shape), str(tensor.dtype)]).encode()
        )
        digest.update(
            tensor.detach()
            .cpu()
            .contiguous()
            .reshape(-1)
            .view(torch.uint8)
            .numpy()
            .tobytes()
        )
    return digest.hexdigest()


def _tap_receipt(
    key: dict[str, Any],
    state: str,
    mono: np.ndarray,
    features: np.ndarray,
    projection: np.ndarray | None,
) -> str:
    frames = max(1, round(len(mono) / key["sample_rate"] * key["frame_rate"]))
    if (
        not re.fullmatch("[0-9a-f]{64}", state)
        or features.dtype != np.float16
        or features.ndim != 2
        or features.shape[0] != frames
        or not features.shape[1]
        or not np.isfinite(features).all()
        or not mono.size
        or not np.isfinite(mono).all()
    ):
        raise ValueError("Invalid Layer-19 features or inputs")
    arrays = [mono, features]
    if key["project_dim"] is not None:
        if (
            projection is None
            or projection.dtype != np.float32
            or projection.ndim != 2
            or not projection.shape[0]
            or projection.shape[1] != key["project_dim"]
            or features.shape[1] != key["project_dim"]
            or not np.isfinite(projection).all()
        ):
            raise ValueError("Invalid Layer-19 projection")
        arrays.append(projection)
    elif projection is not None:
        raise ValueError("Unexpected Layer-19 projection")
    return _fingerprint(
        [
            key,
            state,
            [
                [
                    a.shape,
                    a.dtype.str,
                    hashlib.sha256(np.ascontiguousarray(a).data).hexdigest(),
                ]
                for a in arrays
            ],
        ]
    )


def verified_tap_features(
    artifact: Any, key: dict[str, Any], state: str, mono: np.ndarray
) -> np.ndarray:
    """Verify the complete tap against the expected request and decoded audio."""
    names = {"key", "state_sha256", "features", "receipt"}
    if key["project_dim"] is not None:
        names.add("projection")
    if sorted(artifact.files) != sorted(names) or (
        _fingerprint(json.loads(str(artifact["key"]))) != _fingerprint(key)
        or str(artifact["state_sha256"]) != state
    ):
        raise ValueError("Mismatched Layer-19 receipt")
    features = np.asarray(artifact["features"])
    expected = _tap_receipt(key, state, mono, features, artifact.get("projection"))
    if str(artifact["receipt"]) != expected:
        raise ValueError("Mismatched Layer-19 payload")
    return features


def load_tap_audio_mono(audio_path: Path, sample_rate: int) -> np.ndarray:
    """Load, mono-mix, and resample a tap input to the MuScriptor rate."""
    import librosa

    raw_audio, sr = sf.read(str(audio_path), dtype="float32")
    if raw_audio.ndim == 2:
        mono, _ = phase_safe_stereo_to_mono(raw_audio, sample_rate=int(sr))
    else:
        mono = np.asarray(raw_audio, dtype=np.float32)
    if int(sr) != int(sample_rate):
        mono = librosa.resample(
            mono.astype(np.float32), orig_sr=int(sr), target_sr=int(sample_rate)
        )
    return np.asarray(mono, dtype=np.float32)


def extract_muscriptor_layer19_features(
    audio_path: str | Path,
    layer_index: int = MUSCRIPTOR_TAP_LAYER_INDEX,
    cache_path: str | Path | None = None,
    *,
    model: nn.Module | None = None,
    forward: Callable[[np.ndarray], Any] | None = None,
    model_sha256: str | None = None,
    chunk_duration_sec: float = MUSCRIPTOR_TAP_CHUNK_DURATION_SEC,
    frame_rate: int = MUSCRIPTOR_TAP_FRAME_RATE,
    sample_rate: int = MUSCRIPTOR_TAP_SAMPLE_RATE,
    project_dim: int | None = None,
    force: bool = False,
) -> np.ndarray:
    """Opt-in frozen-encoder tap of MuScriptor Layer-19 hidden states.

    Encodes the audio in 5.0 s windows, capturing encoder block ``layer_index``
    (0-indexed; default 18 = Layer 19 of 24) via a temporary forward hook so
    **no extra MuScriptor forward passes** are made beyond the single existing
    encoder pass per window. Windows are stitched onto a 100 Hz timeline with
    one-frame boundary overlap alignment and returned as float16
    ``(T_100hz, 1024)``. When ``cache_path`` and ``project_dim`` are given,
    the disk cache stores the deterministic 256-D linear projection instead of
    the full frames. The cache identity is SHA-256 of
    ``(audio_sha256, model_sha256, layer_index)`` plus the windowing contract,
    so any audio/model/layer change invalidates it.

    Args:
        audio_path: Guitar stem WAV/FLAC to tap.
        layer_index: 0-indexed encoder block (18 = Layer 19 of 24).
        cache_path: Optional ``.npz`` cache destination.
        model: Module exposing ``transformer.layers`` whose block receives the
            hook; required together with ``forward``.
        forward: Callable running one existing encoder forward on a
            ``(n_samples,)`` float32 chunk.
        model_sha256: Optional checkpoint digest. The receipt also verifies
            the loaded model state independently of this label.
        chunk_duration_sec: Encoder window length in seconds (default 5.0).
        frame_rate: Feature timeline rate in Hz (default 100).
        sample_rate: MuScriptor input rate (default 16000).
        project_dim: When set, cache (and return) the projected dimension.
        force: Recompute even when a valid cache exists.

    Returns:
        ``(T, 1024)`` float16 features (or ``(T, project_dim)`` when
        ``project_dim`` is set).

    Raises:
        ValueError: If the audio is empty, the block cannot be resolved, or
            ``model``/``forward`` are supplied inconsistently.
        RuntimeError: If neither ``model``/``forward`` nor a capturable pass
            is available.
    """
    source = Path(audio_path)
    if not source.is_file():
        raise ValueError(f"Tap audio not found: {source}")
    if (model is None) != (forward is None):
        raise ValueError(
            "extract_muscriptor_layer19_features requires both `model` and "
            "`forward` (the hook target and the existing encoder pass)"
        )
    if model is None or forward is None:
        raise RuntimeError(
            "Layer-19 tap requires an in-process MuScriptor model and forward "
            "callable; the Phase-A CLI subprocess cannot expose hooks. Pass "
            "model=/forward= (see tests/ml/test_muscriptor_layer19_tap.py)."
        )

    audio_sha = file_sha256(source)
    state = _tap_state(model)
    if cache_path is not None and not state:
        raise ValueError("Layer-19 caching requires verifiable model state")
    if model_sha256 is None:
        model_sha256 = (
            state or hashlib.sha256(type(model).__qualname__.encode()).hexdigest()
        )
    mono = load_tap_audio_mono(source, int(sample_rate))
    if mono.size == 0:
        raise ValueError(f"Tap audio has no samples: {source}")

    def verify_inputs() -> None:
        if file_sha256(source) != audio_sha or _tap_state(model) != state:
            raise ValueError("Layer-19 inputs changed during extraction or reuse")

    key = tap_cache_key(
        audio_sha,
        str(model_sha256),
        int(layer_index),
        int(frame_rate),
        float(chunk_duration_sec),
        int(sample_rate),
        project_dim,
    )

    cache_file = Path(cache_path) if cache_path is not None and state else None
    if cache_file is not None and cache_file.is_file() and not force and state:
        try:
            with np.load(cache_file, allow_pickle=False) as cached:
                hit = verified_tap_features(cached, key, state, mono)
        except (BadZipFile, OSError, EOFError, ValueError, KeyError, TypeError):
            pass
        else:
            verify_inputs()
            return hit
    duration_sec = mono.size / float(sample_rate)
    chunk_samples = int(round(float(chunk_duration_sec) * int(sample_rate)))
    advance_frames = max(1, int(round(float(chunk_duration_sec) * int(frame_rate))))

    windows: list[np.ndarray] = []
    n_full = mono.size // chunk_samples
    starts = [i * chunk_samples for i in range(n_full)]
    if mono.size - n_full * chunk_samples > 0:
        starts.append(n_full * chunk_samples)
    for start in starts:
        chunk = mono[start : start + chunk_samples]
        if chunk.size < chunk_samples:
            chunk = np.pad(chunk, (0, chunk_samples - chunk.size))
        windows.append(
            capture_encoder_block_features(
                model,
                partial(forward, chunk.copy()),
                int(layer_index),
            )
        )

    total_frames = max(1, int(round(duration_sec * int(frame_rate))))
    features = stitch_muscriptor_windows(
        windows,
        advance_frames=advance_frames,
        total_frames=total_frames,
    ).astype(np.float16)

    payload: dict[str, Any] = {"key": json.dumps(key)}
    result = features
    if project_dim is not None:
        proj_key = json.dumps(
            {
                "version": MUSCRIPTOR_TAP_VERSION,
                "model_sha256": str(model_sha256),
                "layer_index": int(layer_index),
                "project_dim": int(project_dim),
            },
            sort_keys=True,
        ).encode("utf-8")
        proj_seed = int(hashlib.sha256(proj_key).hexdigest()[:8], 16)
        projected, matrix = project_muscriptor_latents(
            features, int(project_dim), seed=proj_seed
        )
        payload["features"] = projected
        payload["projection"] = matrix
        result = projected
    else:
        payload["features"] = features

    if cache_file is not None and state:
        payload["state_sha256"] = state
        payload["receipt"] = _tap_receipt(
            key, state, mono, result, payload.get("projection")
        )
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=cache_file.parent) as work:
            staged = Path(work) / cache_file.name
            with staged.open("wb") as stream:
                np.savez_compressed(stream, **payload)
            with np.load(staged, allow_pickle=False) as saved:
                verified_tap_features(saved, key, state, mono)
            verify_inputs()
            staged.replace(cache_file)
    return result
