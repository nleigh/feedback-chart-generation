"""Specialist qa packets stage helpers."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, BadZipFile, ZipFile

import soundfile as sf

from src.pipeline.qa_status import (
    KEYBOARD_LISTENING_FILENAME,
    RHYTHM_LISTENING_FILENAME,
    VOCAL_OCTAVE_LISTENING_FILENAME,
)
from src.pipeline.stages.state import SongState
from src.utils.atomic_io import write_json_atomic
from src.utils.hashing import file_sha256


def _prepare_rhythm_listening(
    work_dir: Path,
    mix: Path,
    stems: dict[str, str] | None,
    feedpak: Path,
    duration: float,
) -> dict:
    from src.audio.rhythm_listening_packet import write_rhythm_listening_packet

    if not stems or any(
        role not in stems or not Path(stems[role]).is_file()
        for role in ("guitar", "drums")
    ):
        return {"status": "unavailable", "reason": "missing_guitar_or_drum_stem"}
    destination = work_dir / RHYTHM_LISTENING_FILENAME
    try:
        with ZipFile(feedpak) as chart:
            lead = json.loads(chart.read("arrangements/lead.json"))
        with TemporaryDirectory(dir=work_dir) as directory:
            scratch = Path(directory)
            packet = scratch / "packet"
            report = write_rhythm_listening_packet(
                packet,
                mix=mix,
                guitar=Path(stems["guitar"]),
                drums=Path(stems["drums"]),
                chart_source=feedpak,
                arrangement=lead,
                chart_duration=duration,
            )
            if not report["listening_cases"]:
                return {"status": "unavailable", "reason": "no_listening_cases"}
            archive = scratch / destination.name
            with ZipFile(archive, "w", compression=ZIP_DEFLATED) as bundle:
                for item in sorted(packet.iterdir()):
                    bundle.write(item, item.name)
            archive.replace(destination)
    except (OSError, ValueError, BadZipFile, KeyError, sf.LibsndfileError) as exc:
        print(f"[Rhythm review] Packet unavailable: {exc}")
        return {"status": "unavailable", "reason": "packet_generation_failed"}
    return {
        "status": "pending_review",
        "file": destination.name,
        "packet_id": report["packet_id"],
        "cases": len(report["listening_cases"]),
    }


def publish_listening_packets(state: SongState) -> None:
    """Bind listening receipts to the published chart."""
    export_duration = state.export_duration
    feedpak_path = state.feedpak_path
    keyboard_review = state.keyboard_review
    mix_wav = state.mix_wav
    resolved_qa_mode = state.request.resolved_qa_mode
    sep_stems_map = state.sep_stems_map
    vocal_octave_review = state.vocal_octave_review
    vocals = state.vocals
    work_dir = state.request.work_dir

    rhythm_listening: dict[str, object] = {"status": "not_requested"}
    if resolved_qa_mode != "none" and feedpak_path is not None:
        from src.pipeline.timing_sync import publish_timing_sync

        state.timing_sync = publish_timing_sync(
            feedpak_path, output=work_dir / "timing_sync.json"
        )
        rhythm_listening = _prepare_rhythm_listening(
            work_dir, mix_wav, sep_stems_map, feedpak_path, export_duration
        )
    if (
        feedpak_path is not None
        and keyboard_review.get("status") == "pending_review"
        and sep_stems_map is not None
        and "piano" in sep_stems_map
    ):
        from src.audio.keyboard_listening_packet import write_keyboard_listening_packet

        try:
            raw_chords = keyboard_review.get("chords")
            chord_decisions = (
                [dict(c) for c in raw_chords] if isinstance(raw_chords, list) else []
            )
            keyboard_review["listening"] = write_keyboard_listening_packet(
                work_dir / KEYBOARD_LISTENING_FILENAME,
                feedpak=feedpak_path,
                mix=mix_wav,
                piano=Path(sep_stems_map["piano"]),
                decisions=chord_decisions,
                duration=export_duration,
            )
        except (OSError, ValueError, BadZipFile, KeyError, sf.LibsndfileError) as exc:
            print(f"[Keyboard review] Packet unavailable: {exc}")
            keyboard_review["listening"] = {"status": "unavailable"}
    vocal_packet = work_dir / VOCAL_OCTAVE_LISTENING_FILENAME
    try:
        vocal_packet.unlink(missing_ok=True)
        raw_warnings = vocal_octave_review.get("warnings")
        if (
            feedpak_path is not None
            and vocals
            and isinstance(raw_warnings, list)
            and raw_warnings
        ):
            from src.audio.vocal_pitch_listening import (
                write_vocal_octave_listening_packet,
            )

            vocal_octave_review["listening"] = write_vocal_octave_listening_packet(
                vocal_packet,
                feedpak=feedpak_path,
                vocals=Path(vocals),
                warnings=[dict(w) for w in raw_warnings],
                duration=export_duration,
            )
    except (OSError, ValueError, BadZipFile, KeyError, sf.LibsndfileError) as exc:
        print(f"[Vocal octave review] Packet unavailable: {exc}")
        vocal_octave_review["listening"] = {"status": "unavailable"}
    state.rhythm_listening = rhythm_listening
    write_frontier_packet(state)


def write_frontier_packet(state: SongState) -> None:
    """Seal review evidence against the current package bytes."""
    packet = state.frontier_packet
    path = state.frontier_packet_path
    if path is None or packet is None:
        return
    if state.feedpak_path is not None:
        packet["feedpak_sha256"] = file_sha256(state.feedpak_path)
        digest = state.timing_sync.get("feedpak_sha256")
        if digest and digest != packet["feedpak_sha256"]:
            state.timing_sync = {
                "status": "unavailable",
                "reason": "changed_before_sealing",
            }
    packet["rhythm_listening"] = state.rhythm_listening
    packet["timing_sync"] = state.timing_sync
    packet["keyboard_chord_preview"] = state.keyboard_review
    packet["vocal_octave_review"] = state.vocal_octave_review
    write_json_atomic(path, packet)
