"""Build a versioned corpus from locally supplied, aligned guitar tab."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import tempfile
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
from zipfile import ZipFile

from src.models.chart import STANDARD_E_TUNING
from src.training import guitarset
from src.training.corpus_readers import ReferenceTab, read_local_tab
from src.training.corpus_schema import (
    CorpusAnnotations,
    CorpusManifest,
    CorpusNote,
    CorpusSongRecord,
    Split,
    artist_key,
    sha256,
)


@dataclass
class Source:
    """One audio item with a matching annotation source."""

    name: str
    artist: str
    audio: Path | bytes
    tab: ReferenceTab
    split: Split | None = None


def _local_sources(
    root: Path, kind: str, tuning: list[int], artist: str | None
) -> Iterator[Source]:
    for audio in sorted(root.rglob("*")):
        if not audio.is_file() or audio.suffix.lower() not in {".wav", ".flac", ".mp3"}:
            continue
        suffixes = (
            (".mid", ".midi")
            if kind == "guitartechs"
            else (".musicxml", ".xml", ".gp5", ".jams", ".json")
        )
        files = [
            audio.with_suffix(ext)
            for ext in suffixes
            if audio.with_suffix(ext).is_file()
        ]
        if not files and kind == "local":
            sidecar = audio.parent / "annotations.json"
            if (
                sidecar.is_file()
                and sum(
                    p.suffix.lower() in {".wav", ".flac", ".mp3"}
                    for p in audio.parent.iterdir()
                )
                == 1
            ):
                files.append(sidecar)
        if len(files) != 1:
            raise ValueError(
                f"Expected exactly one annotation for {audio.relative_to(root)}"
            )
        if kind == "guitartechs":
            from src.training.guitar_techs_midi import read_guitar_techs_midi

            values = read_guitar_techs_midi(
                files[0].read_bytes(), open_string_midi=tuning
            )
            tab = ReferenceTab(
                tuning,
                [
                    CorpusNote(
                        start=n["time"],
                        duration=n["sus"],
                        pitch=n["midi_pitch"],
                        string=n["string"],
                        fret=n["fret"],
                    )
                    for n in values["notes"]
                ],
            )
        else:
            tab = read_local_tab(files[0], tuning)
        identity = (
            artist
            or tab.artist
            or (audio.relative_to(root).parts[0] if audio.parent != root else "")
        )
        if not identity:
            raise ValueError(
                f"Provide an artist for {audio.name} in its tab, parent directory or --artist"
            )
        yield Source(audio.relative_to(root).as_posix(), identity, audio, tab)


def _highest_string_position(pitch: int, tuning: list[int]) -> tuple[int, int] | None:
    """Pick the highest string (lowest fret) that sounds a monophonic pitch."""
    for string in range(5, -1, -1):
        fret = int(pitch) - int(tuning[string])
        if 0 <= fret <= 24:
            return string, fret
    return None


def _eg_ipt_sources(
    root: Path, tuning: list[int], artist: str | None
) -> Iterator[Source]:
    """Pool locally extracted EG-IPT single-note recordings into corpus sources."""
    from src.training.open_technique_corpora import iter_eg_ipt_recordings

    for record in iter_eg_ipt_recordings(root):
        if record.pitch_midi is None:
            raise ValueError(
                f"EG-IPT recording lacks pitch metadata: {record.audio.relative_to(root)} "
                "(add metadata.csv/annotations.json or a midi/note-name filename token)"
            )
        position = _highest_string_position(int(record.pitch_midi), tuning)
        if position is None:
            raise ValueError(
                f"EG-IPT pitch {record.pitch_midi} is unreachable in tuning {tuning} "
                f"for {record.audio.name}"
            )
        string, fret = position
        duration = record.duration_sec or 1.0
        note = CorpusNote(
            start=0.0,
            duration=max(0.05, duration - 0.02),
            pitch=int(record.pitch_midi),
            string=string,
            fret=fret,
            techniques=[record.technique]
            if record.technique and record.technique != "unlabeled"
            else [],
        )
        yield Source(
            record.audio.relative_to(root).as_posix(),
            artist or record.artist,
            record.audio,
            ReferenceTab(list(tuning), [note], title=record.audio.stem),
        )


def _goat_tab(tab_path: Path, tuning: list[int]) -> ReferenceTab:
    """Read a GOAT tablature sidecar with the repo's shared tab readers."""
    from src.training.corpus_readers import read_gp5, read_local_tab

    if tab_path.suffix.lower() in {".gp5", ".gp"}:
        return read_gp5(tab_path)
    return read_local_tab(tab_path, tuning)


def _goat_sources(
    root: Path, tuning: list[int], artist: str | None
) -> Iterator[Source]:
    """Pool locally supplied GOAT recordings with their tablature sidecars."""
    from src.training.open_technique_corpora import iter_goat_recordings

    for record in iter_goat_recordings(root):
        if record.tab_path is None:
            continue
        identity = artist or record.artist
        if not identity:
            raise ValueError(
                f"GOAT recording lacks a player directory: {record.audio.name} "
                "(pass --artist or organize audio under per-player folders)"
            )
        yield Source(
            record.audio.relative_to(root).as_posix(),
            identity,
            record.audio,
            _goat_tab(record.tab_path, tuning),
        )


def _guitarset_sources(annotation: Path, audio: Path) -> Iterator[Source]:
    guitarset.verified_archive(annotation, "annotation")
    guitarset.verified_archive(audio, "audio")
    with ZipFile(annotation) as tabs, ZipFile(audio) as audio_zip:
        jam_paths = guitarset.archive_members(tabs, ".jams")
        wav_paths = guitarset.archive_members(audio_zip, "_mic.wav")
        for name, member in sorted(jam_paths.items()):
            identity = guitarset.recording_identity(name)
            split = identity["split"]
            if split not in ("train", "val", "test"):
                continue
            values = guitarset.parse_annotation(
                guitarset.bounded_member(tabs, member, 8 * 1024**2), name
            )
            tuning = list(STANDARD_E_TUNING)
            notes = [
                CorpusNote(
                    start=n["t"],
                    duration=n["d"],
                    pitch=tuning[n["string"]] + n["fret"],
                    string=n["string"],
                    fret=n["fret"],
                )
                for n in values["notes"]
            ]
            yield Source(
                name,
                "GuitarSet " + identity["performer_id"],
                guitarset.bounded_member(audio_zip, wav_paths[name], 32 * 1024**2),
                ReferenceTab(tuning, notes, title=name),
                split,
            )


def _exclusions(path: Path | None) -> set[str]:
    if path is None:
        return set()
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(
            "Exclusion file must be a JSON array of artists, hashes or identity objects"
        )
    result: set[str] = set()
    for row in data:
        values = (
            [row]
            if isinstance(row, str)
            else [
                row[key]
                for key in (
                    "artist",
                    "artist_key",
                    "audio_sha256",
                    "source_sha256",
                    "archive_sha256",
                )
                if isinstance(row, dict) and key in row
            ]
        )
        if not values or any(
            not isinstance(item, str) or not item.strip() for item in values
        ):
            raise ValueError("Invalid exclusion identity")
        result.update(artist_key(item) for item in values)
    return result


def _partitions(keys: list[str]) -> dict[str, Split]:
    ordered = sorted(
        set(keys), key=lambda key: hashlib.sha256(("split-v1:" + key).encode()).digest()
    )
    holdout = max(1, round(len(ordered) * 0.1)) if len(ordered) >= 3 else 0
    return {
        key: "test" if index < holdout else "val" if index < 2 * holdout else "train"
        for index, key in enumerate(ordered)
    }


def _shift(notes: list[CorpusNote], seconds: float) -> list[CorpusNote]:
    return [
        CorpusNote.model_validate(
            {
                **n.model_dump(),
                "start": n.start + seconds,
                "bend_points": [{**p, "t": p["t"] + seconds} for p in n.bend_points],
            }
        )
        for n in notes
    ]


def _clamp_tail_roundoff(
    notes: list[CorpusNote], sample_count: int, sample_rate: int
) -> tuple[list[CorpusNote], int]:
    duration = sample_count / sample_rate
    result = []
    adjusted = 0
    for note in notes:
        excess = note.start + note.duration - duration
        if note.start < duration and 1e-6 < excess <= 1 / sample_rate + 1e-9:
            note = note.model_copy(
                update={
                    "duration": duration - note.start,
                    "bend_points": [
                        point for point in note.bend_points if point["t"] <= duration
                    ],
                }
            )
            adjusted += 1
        result.append(note)
    return result, adjusted


def prepare_corpus(
    sources: Iterator[Source],
    destination: Path,
    *,
    separate: str = "none",
    max_lag_ms: float = 35.0,
    align: bool = False,
    exclude: Path | None = None,
) -> tuple[int, int]:
    """Stage verified audio and publish one artist-disjoint corpus."""
    import librosa
    import numpy as np
    import soundfile as sf
    from scipy.io import wavfile

    from src.audio.multimodal_stem_fusion import phase_safe_stereo_to_mono
    from src.pipeline.contracts import AudioInput
    from src.pipeline.registry import default_registry
    from src.training.corpus_lag import audit_cqt_lag
    from src.utils.gpu_lock import CrossProcessGPULock

    if not 0 < max_lag_ms <= 35:
        raise ValueError("--max-lag-ms must be positive and at most 35")
    destination = destination.resolve()
    if destination.exists():
        raise FileExistsError(f"Output already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    excluded = _exclusions(exclude)
    admitted: list[CorpusSongRecord] = []
    planned = list(sources)
    assignments = _partitions([artist_key(item.artist) for item in planned])
    preset_splits: dict[str, Split] = {}
    for item in planned:
        if item.split:
            key = artist_key(item.artist)
            if preset_splits.setdefault(key, item.split) != item.split:
                raise ValueError("Conflicting splits for the same artist")
    assignments.update(preset_splits)
    rejected: list[dict[str, Any]] = []
    seen: set[str] = set()

    with tempfile.TemporaryDirectory(dir=destination.parent) as directory:
        stage = Path(directory) / "corpus"
        stage.mkdir()
        for source in planned:
            digest = (
                sha256(source.audio)
                if isinstance(source.audio, Path)
                else hashlib.sha256(source.audio).hexdigest()
            )
            identity = artist_key(source.artist)
            if identity in excluded or digest in excluded or digest in seen:
                rejected.append(
                    {"source": source.name, "reason": "excluded_or_duplicate_identity"}
                )
                continue
            token = (
                re.sub(r"[^a-zA-Z0-9_-]+", "-", Path(source.name).stem).strip("_-")[:45]
                or "song"
            )
            song_id = f"{token}-{digest[:12]}"
            tab = source.tab
            try:
                with tempfile.TemporaryDirectory(dir=directory) as working:
                    audio_source = (
                        str(source.audio)
                        if isinstance(source.audio, Path)
                        else io.BytesIO(source.audio)
                    )
                    data, sr = sf.read(audio_source, dtype="float32", always_2d=True)
                    if len(data) / sr > 600:
                        raise ValueError(
                            "Split recordings longer than 10 minutes before corpus admission"
                        )
                    if separate != "none":
                        folder = Path(working)
                        mix = folder / "mix.wav"
                        sf.write(mix, data, sr, subtype="FLOAT")
                        audio = AudioInput(mix, mix, sr, len(data) / sr)
                        registry = default_registry()
                        backends = (
                            ("bs_roformer", "htdemucs_6s")
                            if separate == "auto"
                            else (
                                {"roformer": "bs_roformer", "demucs": "htdemucs_6s"}[
                                    separate
                                ],
                            )
                        )
                        lock = CrossProcessGPULock("prepare_corpus")
                        lock.acquire()
                        try:
                            for backend in backends:
                                stems = registry.resolve("separator", backend).separate(
                                    audio, folder
                                )
                                if stems.backend != "none":
                                    break
                            else:
                                raise ValueError(
                                    "Requested guitar separator is unavailable"
                                )
                            data, sr = sf.read(
                                stems.guitar, dtype="float32", always_2d=True
                            )
                        finally:
                            lock.release()
                mono, _ = phase_safe_stereo_to_mono(data, sample_rate=sr)
                audio22 = (
                    librosa.resample(mono, orig_sr=sr, target_sr=22050)
                    if sr != 22050
                    else mono
                )
                lead, rhythm = tab.lead, tab.rhythm
                applied_shift = 0.0
                if len(lead) == 1 and lead[0].techniques:
                    audit_record = {
                        "admitted": True,
                        "best_lag_ms": 0.0,
                        "best_lag_sec": 0.0,
                        "z_best": 0.0,
                        "reject_reason": "",
                        "mode": "isolated_single_note",
                        "applied_shift_sec": 0.0,
                    }
                else:
                    audit = audit_cqt_lag(audio22, 22050, lead, max_lag_ms=max_lag_ms)
                    original = audit
                    if (
                        align
                        and audit.reject_reason == "misaligned_global_lag"
                        and audit.z_best >= 2.2
                    ):
                        applied_shift = audit.best_lag_ms / 1000
                        lead, rhythm = (
                            _shift(lead, applied_shift),
                            _shift(rhythm, applied_shift),
                        )
                        audit = audit_cqt_lag(
                            audio22, 22050, lead, max_lag_ms=max_lag_ms
                        )
                    audit_record = {
                        **asdict(audit),
                        "admitted": audit.admitted,
                        "original": asdict(original),
                        "applied_shift_sec": applied_shift,
                    }
                    if not audit.admitted:
                        rejected.append(
                            {
                                "source": source.name,
                                "reason": audit.reject_reason,
                                "lag_audit": audit_record,
                            }
                        )
                        continue
                audio16 = librosa.resample(audio22, orig_sr=22050, target_sr=16000)
                lead, lead_adjusted = _clamp_tail_roundoff(lead, len(audio22), 22050)
                rhythm, rhythm_adjusted = _clamp_tail_roundoff(
                    rhythm, len(audio22), 22050
                )
                if lead_adjusted or rhythm_adjusted:
                    audit_record["tail_roundoff_notes"] = (
                        lead_adjusted + rhythm_adjusted
                    )
                annotations = CorpusAnnotations.model_validate(
                    dict(
                        technique_supervision=tab.technique_supervision,
                        song_id=song_id,
                        duration_sec=len(audio22) / 22050,
                        effective_open_midi=tab.tuning,
                        lead_notes=lead,
                        rhythm_only_notes=rhythm,
                        lag_audit=audit_record,
                        capo=tab.capo,
                        artist=source.artist,
                        tuning_high_to_low=[
                            value - tab.capo for value in reversed(tab.tuning)
                        ],
                    )
                )
            except (ValueError, OSError, sf.LibsndfileError) as exc:
                rejected.append(
                    {
                        "source": source.name,
                        "reason": "invalid_input",
                        "detail": str(exc),
                    }
                )
                continue
            song = stage / song_id
            song.mkdir()
            wavfile.write(
                song / "guitar_16k.wav",
                16000,
                np.asarray(audio16, dtype=np.float32),
            )
            wavfile.write(
                song / "guitar_22k.wav",
                22050,
                np.asarray(audio22, dtype=np.float32),
            )
            (song / "annotations.json").write_text(
                annotations.model_dump_json(indent=2) + "\n", encoding="utf-8"
            )
            final = destination / song_id
            admitted.append(
                CorpusSongRecord(
                    song_id=song_id,
                    artist=source.artist,
                    artist_key=identity,
                    title=tab.title or token,
                    split=assignments[identity],
                    guitar_16k=final / "guitar_16k.wav",
                    guitar_22k=final / "guitar_22k.wav",
                    annotations=final / "annotations.json",
                    audio_sha256=sha256(song / "guitar_22k.wav"),
                    source_sha256=digest,
                    annotation_sha256=sha256(song / "annotations.json"),
                    guitar_16k_sha256=sha256(song / "guitar_16k.wav"),
                    lag_audit=audit_record,
                    duration_sec=annotations.duration_sec,
                    open_midi=[pitch - tab.capo for pitch in tab.tuning],
                    effective_open_midi=tab.tuning,
                    capo=tab.capo,
                    n_lead_notes=len(lead),
                    n_rhythm_only_notes=len(rhythm),
                    alignment=audit_record,
                )
            )
            seen.add(digest)
        if admitted:
            CorpusManifest(songs=admitted)
        (stage / "corpus_manifest.json").write_text(
            json.dumps([row.model_dump(mode="json") for row in admitted], indent=2)
            + "\n",
            encoding="utf-8",
        )
        (stage / "rejected_manifest.json").write_text(
            json.dumps(rejected, indent=2) + "\n", encoding="utf-8"
        )
        os.rename(stage, destination)
    return len(admitted), len(rejected)


def main(argv: list[str] | None = None) -> None:
    """Prepare an artist-disjoint, local-audio training corpus."""
    parser = argparse.ArgumentParser(prog="feedback-chart-generation prepare-corpus")
    parser.add_argument("source", type=Path)
    parser.add_argument(
        "--format",
        choices=("local", "guitarset", "guitartechs", "eg-ipt", "goat"),
        default="local",
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--guitarset-audio", type=Path)
    parser.add_argument("--artist")
    parser.add_argument("--open-midi", type=int, nargs=6)
    parser.add_argument("--separate", choices=("auto", "roformer", "demucs", "none"))
    parser.add_argument("--max-lag-ms", default=35.0, type=float)
    parser.add_argument(
        "--align",
        action="store_true",
        help="Correct and re-audit a confident offset on local rehearsal stems",
    )
    parser.add_argument("--exclude-identities", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.align and args.format != "local":
            raise ValueError("--align is limited to local rehearsal stems")
        if args.format == "guitarset":
            if args.guitarset_audio is None:
                raise ValueError(
                    "--guitarset-audio must point to the verified microphone-audio ZIP"
                )
            sources = _guitarset_sources(args.source, args.guitarset_audio)
        elif args.format in ("eg-ipt", "goat"):
            if not args.source.is_dir():
                raise ValueError(
                    "Source must be a folder of locally extracted recordings"
                )
            fallback_tuning = args.open_midi or list(STANDARD_E_TUNING)
            if args.format == "eg-ipt":
                sources = _eg_ipt_sources(args.source, fallback_tuning, args.artist)
            else:
                sources = _goat_sources(args.source, fallback_tuning, args.artist)
        else:
            if not args.source.is_dir():
                raise ValueError("Source must be a folder of paired local inputs")
            if args.format == "guitartechs" and not args.open_midi:
                raise ValueError("GuitarTechs requires explicit --open-midi values")
            sources = _local_sources(
                args.source,
                args.format,
                args.open_midi or list(STANDARD_E_TUNING),
                args.artist,
            )
        accepted, rejected = prepare_corpus(
            sources,
            args.out,
            separate=args.separate or ("auto" if args.format == "local" else "none"),
            max_lag_ms=args.max_lag_ms,
            align=args.align,
            exclude=args.exclude_identities,
        )
    except (ValueError, OSError, ImportError) as exc:
        parser.error(str(exc))
    print(
        json.dumps(
            {
                "admitted": accepted,
                "rejected": rejected,
                "manifest": str(args.out / "corpus_manifest.json"),
            }
        )
    )
    if not accepted:
        raise SystemExit(1)
