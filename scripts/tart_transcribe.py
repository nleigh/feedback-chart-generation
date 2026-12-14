"""Run the locally installed TART pipeline on one audio file with stereo-safe prep and tuning."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from xml.etree import ElementTree

import librosa
import numpy as np
import pretty_midi

_THIS_DIR = Path(__file__).resolve().parent
if _THIS_DIR.name == "workers":
    REPO_ROOT = _THIS_DIR.parents[1]
    TRIAL = REPO_ROOT / "scratch" / "tart-trial"
elif _THIS_DIR.name == "scripts":
    REPO_ROOT = _THIS_DIR.parent
    TRIAL = REPO_ROOT / "scratch" / "tart-trial"
else:
    TRIAL = _THIS_DIR
    REPO_ROOT = TRIAL.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.audio.multimodal_stem_fusion import prepare_phase_safe_mono_wav  # noqa: E402
from src.config import resolve_models_dir, resolve_tart_trial  # noqa: E402
from src.models.crnn_contract import canonical_sha256, file_sha256  # noqa: E402
from src.orchestration.process_lock import ProcessLock  # noqa: E402

if _THIS_DIR.name in {"workers", "scripts"}:
    TRIAL = resolve_tart_trial()
UPSTREAM = TRIAL / "upstream"

_TART_MODELS_DIR = resolve_models_dir() / "tart-finetuned"
DEFAULT_FINETUNED_STAGE1 = _TART_MODELS_DIR / "stage1" / "best_stage1_wise.pth"
DEFAULT_FINETUNED_STAGE1_FALLBACK = _TART_MODELS_DIR / "stage1" / "best_stage1.pth"
DEFAULT_WISE_SUMMARY = _TART_MODELS_DIR / "wise_ft_val_summary.json"
DEFAULT_FINETUNED_STAGE1_SUMMARY = (
    _TART_MODELS_DIR / "stage1" / "stage1_training_summary.json"
)
DEFAULT_FINETUNED_AUDIOFRET = _TART_MODELS_DIR / "audiofret" / "audiofret_active.pt"
DEFAULT_FINETUNED_AUDIOFRET_CANDIDATES: tuple[Path, ...] = (
    DEFAULT_FINETUNED_AUDIOFRET,
    _TART_MODELS_DIR / "audiofret" / "audiofret_wise70.pt",
    _TART_MODELS_DIR / "audiofret" / "audiofret_wise35.pt",
    _TART_MODELS_DIR / "audiofret" / "best_audiofret.pt",
)
DEFAULT_FINETUNED_AUDIOFRET_FALLBACK = DEFAULT_FINETUNED_AUDIOFRET_CANDIDATES[-1]
DEFAULT_FINETUNED_AUDIOFRET_MUSCRIPTOR = (
    _TART_MODELS_DIR / "audiofret" / "audiofret_muscriptor_active.pt"
)
DEFAULT_FINETUNED_AUDIOFRET_MUSCRIPTOR_CANDIDATES: tuple[Path, ...] = (
    DEFAULT_FINETUNED_AUDIOFRET_MUSCRIPTOR,
)
VALID_AUDIOFRET_DETECTORS: tuple[str, ...] = ("auto", "kong", "muscriptor")
UPSTREAM_STAGE1 = (
    UPSTREAM
    / "models/audio_to_midi/gaps_goat_guitartechs_leduc_limited_regress_onset_offset_frame_velocity_bce_log332_iter2000_lr1e-05_bs4.pth"
)
UPSTREAM_AUDIOFRET = UPSTREAM / "models/string-fret/audiofret.pt"
_CACHE_POINTER = "verified-cache.json"


def resolve_audiofret_detector(
    audiofret_detector: str = "auto",
    *,
    input_midi: Path | None = None,
) -> str:
    """Resolve the active AudioFret detector route ('kong' or 'muscriptor')."""
    route = str(audiofret_detector).strip().lower()
    if route not in VALID_AUDIOFRET_DETECTORS:
        raise ValueError(f"Unsupported AudioFret detector route: {audiofret_detector}")
    if route == "auto":
        return "muscriptor" if input_midi is not None else "kong"
    return route


def resolve_default_audiofret_checkpoint(
    candidates: tuple[Path, ...] | None = None,
    *,
    detector: str = "kong",
    muscriptor_candidates: tuple[Path, ...] | None = None,
) -> Path | None:
    """Return the highest-priority promoted AudioFret checkpoint for the detector route."""
    if candidates is not None:
        for cand in candidates:
            if cand.is_file():
                return cand
        return None
    route = str(detector).strip().lower()
    if route not in ("kong", "muscriptor"):
        raise ValueError(f"Unsupported AudioFret detector: {detector}")
    ms_cands = (
        muscriptor_candidates
        if muscriptor_candidates is not None
        else DEFAULT_FINETUNED_AUDIOFRET_MUSCRIPTOR_CANDIDATES
    )
    search_order = (
        (*ms_cands, *DEFAULT_FINETUNED_AUDIOFRET_CANDIDATES)
        if route == "muscriptor"
        else DEFAULT_FINETUNED_AUDIOFRET_CANDIDATES
    )
    for cand in search_order:
        if cand.is_file():
            return cand
    return None


def _identify(path: Path | None) -> dict[str, str] | None:
    if path is None or not path.is_file():
        return None
    return {"path": str(path.resolve()), "sha256": file_sha256(path)}


def _tab_fingerprints(output: Path) -> dict[str, str]:
    return {
        name: file_sha256(output / name)
        for name in ("tart.jams", "tart.audiofret_priors.json", "tart.mid")
        if (output / name).is_file()
    }


def _cached_tab(parent: Path, identity: dict) -> dict | None:
    try:
        receipt = json.loads((parent / _CACHE_POINTER).read_text(encoding="utf-8"))
        directory = receipt["directory"]
        if (
            receipt["identity"] != identity
            or Path(directory).name != directory
            or not directory.startswith("verified-")
            or "tart.jams" not in receipt["files"]
            or _tab_fingerprints(parent / directory) != receipt["files"]
        ):
            return None
        return receipt | {"output": str(parent / directory), "cache_hit": True}
    except (OSError, KeyError, TypeError, ValueError):
        return None


def transcribe(
    audio: Path,
    output: Path,
    rhythm: Path | None,
    tempo: int | None,
    *,
    open_midi: str | None = None,
    capo: int = 0,
    skip_techniques: bool = False,
    stage1_ckpt: Path | None = None,
    stage1_arch: str = "auto",
    audiofret_ckpt: Path | None = None,
    audiofret_detector: str = "auto",
    onset_threshold: float | None = None,
    frame_threshold: float | None = None,
    offset_threshold: float | None = None,
    corroboration_midi: Path | None = None,
    input_midi: Path | None = None,
    analysis_min_dur_sec: float = 0.0,
    max_notes_per_chunk: int = 100,
    use_pretrained: bool = False,
    verified_cache: bool = False,
    backend: str = "auto",
) -> dict | None:
    """Export and verify MIDI, timed tab, soft AudioFret priors, and MusicXML."""
    if analysis_min_dur_sec < 0.0:
        raise ValueError("analysis_min_dur_sec must be nonnegative")
    if max_notes_per_chunk < 1:
        raise ValueError("max_notes_per_chunk must be positive")
    env_backend = os.environ.get("RS_TART_BACKEND", "").strip().lower()
    backend_norm = (
        str(env_backend if (backend == "auto" and env_backend) else (backend or "auto"))
        .strip()
        .lower()
    )
    if backend_norm not in ("auto", "native", "legacy"):
        raise ValueError(f"Unsupported TART backend: {backend}")
    interpreter = TRIAL / (
        "env/Scripts/python.exe" if os.name == "nt" else "env/bin/python"
    )
    use_native = backend_norm == "native" or (
        backend_norm == "auto"
        and (not interpreter.is_file() or not (UPSTREAM / "predict.py").is_file())
    )
    audio = audio.resolve(strict=True)
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if not verified_cache and any(output.iterdir()):
        raise FileExistsError(f"Choose an empty output folder: {output}")

    resolved_s1 = stage1_ckpt
    resolved_af = audiofret_ckpt
    resolved_af_detector = resolve_audiofret_detector(
        audiofret_detector, input_midi=input_midi
    )
    resolved_on = onset_threshold
    resolved_fr = frame_threshold
    resolved_off = offset_threshold
    if not use_pretrained:
        if resolved_s1 is None:
            if DEFAULT_FINETUNED_STAGE1.is_file():
                resolved_s1 = DEFAULT_FINETUNED_STAGE1
            elif DEFAULT_FINETUNED_STAGE1_FALLBACK.is_file():
                resolved_s1 = DEFAULT_FINETUNED_STAGE1_FALLBACK
        if resolved_s1 is not None:
            cal_th: dict[str, float] = {}
            if DEFAULT_WISE_SUMMARY.is_file():
                try:
                    cal_th = (
                        json.loads(DEFAULT_WISE_SUMMARY.read_text(encoding="utf-8"))
                        .get("stage1", {})
                        .get("best_th", {})
                    )
                except Exception:
                    cal_th = {}
            if not cal_th and DEFAULT_FINETUNED_STAGE1_SUMMARY.is_file():
                try:
                    cal_th = (
                        json.loads(
                            DEFAULT_FINETUNED_STAGE1_SUMMARY.read_text(encoding="utf-8")
                        ).get("calibrated_thresholds")
                        or {}
                    )
                except Exception:
                    cal_th = {}
            if resolved_on is None and "onset_threshold" in cal_th:
                resolved_on = float(cal_th["onset_threshold"])
            if resolved_fr is None and "frame_threshold" in cal_th:
                resolved_fr = float(cal_th["frame_threshold"])
            if resolved_off is None and "offset_threshold" in cal_th:
                resolved_off = float(cal_th["offset_threshold"])
        if resolved_af is None:
            resolved_af = resolve_default_audiofret_checkpoint(
                detector=resolved_af_detector
            )

    parent = output
    identity = None
    if verified_cache:
        if not skip_techniques or tempo is None:
            raise ValueError(
                "Verified TART caching requires explicit tempo and skipped techniques"
            )
        identity = {
            "contract": "tart-tab-cache-v1",
            "audio": _identify(audio),
            "external_midi": _identify(input_midi),
            "corroboration_midi": _identify(corroboration_midi),
            "stage1_checkpoint": _identify(
                None if input_midi else resolved_s1 or UPSTREAM_STAGE1
            ),
            "finetuned_stage1": input_midi is None and resolved_s1 is not None,
            "audiofret_detector": resolved_af_detector,
            "audiofret_checkpoint": _identify(resolved_af or UPSTREAM_AUDIOFRET),
            "settings": dict(
                tempo=tempo,
                open_midi=open_midi,
                capo=capo,
                stage1_arch=stage1_arch,
                onset=resolved_on,
                frame=resolved_fr,
                offset=resolved_off,
                analysis_min_dur_sec=float(analysis_min_dur_sec),
                max_notes_per_chunk=int(max_notes_per_chunk),
            ),
            "runtime": {
                str(path.relative_to(REPO_ROOT)): file_sha256(path)
                for path in (
                    (
                        Path(__file__),
                        REPO_ROOT / "src/ml/tart_stage1.py",
                        REPO_ROOT / "src/ml/tart_audiofret.py",
                        REPO_ROOT / "src/ml/tart_native.py",
                        REPO_ROOT / "src/ml/audiofret_vocabulary.py",
                        REPO_ROOT / "src/audio/multimodal_stem_fusion.py",
                    )
                    if use_native
                    else (
                        Path(__file__),
                        UPSTREAM / "predict.py",
                        UPSTREAM
                        / "t5_fretting_transformer/universal_tokenizer/tokenizer.json",
                        *sorted((UPSTREAM / "pipeline_utils").rglob("*.py")),
                        REPO_ROOT / "src/audio/multimodal_stem_fusion.py",
                    )
                )
                if path.is_file()
            },
            "backend": "native" if use_native else "legacy",
        }
        cached = _cached_tab(parent, identity)
        if cached is not None:
            return cached
        prefix = f"verified-{canonical_sha256(identity)[:12]}-"
        output = Path(tempfile.mkdtemp(prefix=prefix, dir=parent))

    phase_safe_wav = output / f"{audio.stem}_phase_safe.wav"
    _, stereo_report = prepare_phase_safe_mono_wav(audio, phase_safe_wav)
    (output / "stereo_prep.json").write_text(
        json.dumps(stereo_report, indent=2), encoding="utf-8"
    )

    beats: list[float] = []
    if tempo is None:
        samples, rate = librosa.load(rhythm or phase_safe_wav, sr=22050, mono=True)
        bpm, times = librosa.beat.beat_track(y=samples, sr=rate, units="time")
        beats = [float(t) for t in times]
        tempo = round(float(np.asarray(bpm).item())) or 120
    if tempo <= 0:
        raise ValueError("Tempo must be positive")
    (output / "pulse.json").write_text(json.dumps(dict(bpm=tempo, beats=beats)))

    if use_native:
        from src.ml.tart_native import run_tart_native

        effective_s1 = resolved_s1 or (
            UPSTREAM_STAGE1 if UPSTREAM_STAGE1.is_file() else None
        )
        effective_af = resolved_af or (
            UPSTREAM_AUDIOFRET if UPSTREAM_AUDIOFRET.is_file() else None
        )
        run_tart_native(
            phase_safe_wav,
            output,
            tempo=tempo,
            open_midi=open_midi,
            capo=int(capo),
            stage1_ckpt=effective_s1,
            stage1_arch=stage1_arch,
            audiofret_ckpt=effective_af,
            onset_threshold=resolved_on,
            frame_threshold=resolved_fr,
            offset_threshold=resolved_off,
            corroboration_midi=corroboration_midi,
            input_midi=input_midi,
            analysis_min_dur_sec=float(analysis_min_dur_sec),
            max_notes_per_chunk=int(max_notes_per_chunk),
        )
        files = {
            name: output / name
            for name in (
                "tart.mid",
                "tart.jams",
                "tart.musicxml",
                "techniques.json",
                "tart.audiofret_priors.json",
            )
            if (output / name).is_file()
        }
        midi = pretty_midi.PrettyMIDI(str(files["tart.mid"]))
        jam = json.loads(files["tart.jams"].read_text(encoding="utf-8"))
        tab = next(
            a["data"] for a in jam["annotations"] if a["namespace"] == "tab_note"
        )
        if len(tab) != sum(len(i.notes) for i in midi.instruments):
            raise ValueError(
                "The MIDI and timed tablature contain different note counts"
            )
        score = ElementTree.parse(files["tart.musicxml"]).getroot()
        if score.tag != "score-partwise" or not score.findall("part"):
            raise ValueError("Invalid TART MusicXML score")
    else:
        environment = dict(
            os.environ,
            USE_TF="0",
            PYTHONUTF8="1",
            PYTHONIOENCODING="utf-8",
            PYTHONUNBUFFERED="1",
            OMP_NUM_THREADS="4",
            TF_NUM_INTRAOP_THREADS="4",
            TF_NUM_INTEROP_THREADS="2",
        )
        command = [
            str(interpreter),
            "predict.py",
            "--audio_path",
            str(phase_safe_wav),
            "--tempo",
            str(tempo),
            "--capo",
            str(int(capo)),
        ]
        if open_midi:
            command.extend(["--tuning", str(open_midi)])
        if skip_techniques:
            command.append("--skip_techniques")
        if resolved_s1 is not None:
            command.extend(["--stage1_ckpt", str(resolved_s1)])
        if stage1_arch and stage1_arch != "auto":
            command.extend(["--stage1_arch", str(stage1_arch)])
        if resolved_af is not None:
            command.extend(["--audiofret_ckpt", str(resolved_af)])
        if resolved_on is not None:
            command.extend(["--onset_threshold", str(resolved_on)])
        if resolved_fr is not None:
            command.extend(["--frame_threshold", str(resolved_fr)])
        if resolved_off is not None:
            command.extend(["--offset_threshold", str(resolved_off)])
        if corroboration_midi is not None and corroboration_midi.is_file():
            command.extend(["--corroboration_midi", str(corroboration_midi.resolve())])
        if input_midi is not None and input_midi.is_file():
            command.extend(["--input_midi", str(input_midi.resolve())])
        if analysis_min_dur_sec > 0.0:
            command.extend(["--analysis_min_dur_sec", str(float(analysis_min_dur_sec))])
        if int(max_notes_per_chunk) != 100:
            command.extend(["--max_notes_per_chunk", str(int(max_notes_per_chunk))])

        log_file = output / "inference.log"
        lock = ProcessLock(TRIAL / "inference.lock")
        try:
            lock.acquire_blocking(timeout_seconds=0)
        except TimeoutError as exc:
            raise RuntimeError(
                "The local TART checkout is transcribing another file"
            ) from exc
        try:
            start = time.time()
            with log_file.open("w", encoding="utf-8") as log:
                result = subprocess.run(
                    command,
                    cwd=UPSTREAM,
                    env=environment,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
            if result.returncode:
                raise RuntimeError(
                    f"TART exited with {result.returncode}. See {log_file}"
                )
            stem_name = phase_safe_wav.stem
            files = {
                f"tart.{ext}": UPSTREAM / "results" / f"{stem_name}.{ext}"
                for ext in ("mid", "jams", "musicxml")
            }
            files["techniques.json"] = UPSTREAM / "model_outputs/predictions.json"
            for path in files.values():
                if (
                    not path.is_file()
                    or path.stat().st_mtime < start
                    or not path.stat().st_size
                ):
                    raise RuntimeError(
                        f"TART did not generate a fresh {path.name}. See {log_file}"
                    )
            priors_src = UPSTREAM / "results" / f"{stem_name}.audiofret_priors.json"
            if priors_src.is_file() and priors_src.stat().st_mtime >= start:
                files["tart.audiofret_priors.json"] = priors_src
            midi = pretty_midi.PrettyMIDI(str(files["tart.mid"]))
            jam = json.loads(files["tart.jams"].read_text(encoding="utf-8"))
            tab = next(
                a["data"] for a in jam["annotations"] if a["namespace"] == "tab_note"
            )
            if len(tab) != sum(len(i.notes) for i in midi.instruments):
                raise ValueError(
                    "The MIDI and timed tablature contain different note counts"
                )
            score = ElementTree.parse(files["tart.musicxml"]).getroot()
            if score.tag != "score-partwise" or not score.findall("part"):
                raise ValueError("Invalid TART MusicXML score")
            for name, path in files.items():
                shutil.copy2(path, output / name)
        finally:
            lock.release()

    print(
        f"TART wrote {len(tab)} timed notes to {output} "
        f"(stereo={stereo_report['mode']}, tuning={open_midi or 'std'}, "
        f"priors={'tart.audiofret_priors.json' in files})",
        flush=True,
    )
    if identity is None:
        return None
    for key in (
        "audio",
        "external_midi",
        "corroboration_midi",
        "stage1_checkpoint",
        "audiofret_checkpoint",
    ):
        artifact = identity[key]
        if artifact is not None and file_sha256(artifact["path"]) != artifact["sha256"]:
            raise RuntimeError(f"TART input changed while transcribing: {key}")
    receipt = {
        "identity": identity,
        "directory": output.name,
        "files": _tab_fingerprints(output),
    }
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=parent, delete=False
    ) as pointer:
        json.dump(receipt, pointer, indent=2)
    Path(pointer.name).replace(parent / _CACHE_POINTER)
    return receipt | {"output": str(output), "cache_hit": False}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--rhythm", type=Path, help="Optional drum or mix WAV for tempo"
    )
    parser.add_argument("--tempo", type=int, help="Use this BPM for score export")
    parser.add_argument(
        "--open-midi",
        type=str,
        default=None,
        help="Comma-separated low-to-high MIDI open string pitches (e.g. 38,45,50,55,59,64)",
    )
    parser.add_argument("--capo", type=int, default=0)
    parser.add_argument("--skip-techniques", action="store_true")
    parser.add_argument("--stage1-ckpt", type=Path, default=None)
    parser.add_argument(
        "--stage1-arch",
        type=str,
        default="auto",
        choices=("auto", "kong_crnn", "hft_transformer"),
    )
    parser.add_argument("--audiofret-ckpt", type=Path, default=None)
    parser.add_argument(
        "--audiofret-detector",
        type=str,
        default="auto",
        choices=VALID_AUDIOFRET_DETECTORS,
        help="Detector-specific AudioFret route: auto (muscriptor when --input-midi is set, else kong), kong, or muscriptor.",
    )
    parser.add_argument("--onset-threshold", type=float, default=None)
    parser.add_argument("--frame-threshold", type=float, default=None)
    parser.add_argument("--offset-threshold", type=float, default=None)
    parser.add_argument("--corroboration-midi", type=Path, default=None)
    parser.add_argument("--input-midi", type=Path, default=None)
    parser.add_argument(
        "--analysis-min-dur-sec",
        type=float,
        default=0.0,
        help="Optional minimum note analysis window (sec) for AudioFret mel/token extraction without altering exported durations.",
    )
    parser.add_argument(
        "--max-notes-per-chunk",
        type=int,
        default=100,
        help="Maximum notes per AudioFret sliding inference chunk (default: 100).",
    )
    parser.add_argument("--pretrained", action="store_true")
    parser.add_argument("--verified-cache", action="store_true")
    parser.add_argument(
        "--backend",
        choices=("auto", "native", "legacy"),
        default="auto",
        help="Execution backend: native in-repo PyTorch (default for skip-techniques/public installs) or legacy scratch/tart-trial subprocess.",
    )
    args = parser.parse_args()
    receipt = transcribe(
        args.audio,
        args.output,
        args.rhythm,
        args.tempo,
        open_midi=args.open_midi,
        capo=args.capo,
        skip_techniques=args.skip_techniques,
        stage1_ckpt=args.stage1_ckpt,
        stage1_arch=args.stage1_arch,
        audiofret_ckpt=args.audiofret_ckpt,
        audiofret_detector=args.audiofret_detector,
        onset_threshold=args.onset_threshold,
        frame_threshold=args.frame_threshold,
        offset_threshold=args.offset_threshold,
        corroboration_midi=args.corroboration_midi,
        input_midi=args.input_midi,
        analysis_min_dur_sec=args.analysis_min_dur_sec,
        max_notes_per_chunk=args.max_notes_per_chunk,
        use_pretrained=args.pretrained,
        verified_cache=args.verified_cache,
        backend=args.backend,
    )
    if receipt is not None:
        print(json.dumps(receipt), flush=True)
