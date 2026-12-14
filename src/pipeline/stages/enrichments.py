"""Specialist companions stage helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.pipeline.stages.state import SongState


def add_sidecar_arrangements(state: SongState) -> None:
    """Attach timeline, notation, optional keys, drums and lyric sidecars."""
    arrangements_manifest = state.arrangements_manifest
    beats = state.beats
    capo_val = state.capo_val
    drums_mode = state.request.drums_mode
    eff_open_midi = state.eff_open_midi
    export_duration = state.export_duration
    extra_arrangements = state.extra_arrangements
    include_notation = state.request.include_notation
    karaoke_mode = state.request.karaoke_mode
    lrc_path = state.request.lrc_path
    meter_map = state.meter_map
    mix_wav = state.mix_wav
    piano_mode = state.request.piano_mode
    refined_notes = state.refined_notes
    sections = state.sections
    sep_stems_map = state.sep_stems_map
    target_wav = state.target_wav
    tuning_offsets = state.tuning_offsets

    from src.formatting.feedpak_enrichments import (
        build_song_timeline_payload,
        detect_song_key_events,
    )
    from src.formatting.feedpak_notation import build_feedback_notation_payload

    sidecar_blobs: dict[str, bytes] = {}
    raw_ts_events = (
        meter_map.get("time_signature_events") if isinstance(meter_map, dict) else None
    )
    timeline_ts_events = raw_ts_events if isinstance(raw_ts_events, list) else None
    timeline_payload = build_song_timeline_payload(
        beats, sections, time_signatures=timeline_ts_events
    )
    sidecar_blobs["song_timeline.json"] = json.dumps(
        timeline_payload, separators=(",", ":")
    ).encode("utf-8")

    keys_payload = detect_song_key_events(
        refined_notes, beats, export_duration, eff_open_midi
    )
    if keys_payload.get("events"):
        sidecar_blobs["keys.json"] = json.dumps(
            keys_payload, separators=(",", ":")
        ).encode("utf-8")

    if include_notation:
        lead_notation = build_feedback_notation_payload(
            refined_notes,
            beats,
            eff_open_midi,
            instrument="guitar",
            clef="G2",
            label="Lead Guitar",
            capo=capo_val,
            tuning_offsets=tuning_offsets,
            time_signatures=timeline_ts_events,
        )
        sidecar_blobs["arrangements/notation_lead.json"] = json.dumps(
            lead_notation, separators=(",", ":")
        ).encode("utf-8")
        arrangements_manifest[0]["notation"] = "arrangements/notation_lead.json"

    karaoke_report: dict[str, Any] = {"status": "off"}
    if karaoke_mode != "off":
        from src.ml.feedpak_karaoke import build_feedback_karaoke_sidecars

        v_stem = (
            Path(sep_stems_map["vocals"])
            if isinstance(sep_stems_map, dict) and "vocals" in sep_stems_map
            else None
        )
        karaoke_report = build_feedback_karaoke_sidecars(
            v_stem, mix_wav, export_duration, lrc_path=lrc_path, mode=karaoke_mode
        )
        if karaoke_report.get("lyrics"):
            sidecar_blobs["lyrics.json"] = json.dumps(
                karaoke_report["lyrics"], separators=(",", ":")
            ).encode("utf-8")
        if karaoke_report.get("vocal_pitch"):
            sidecar_blobs["vocal_pitch.json"] = json.dumps(
                karaoke_report["vocal_pitch"], separators=(",", ":")
            ).encode("utf-8")

    drums_report: dict[str, Any] = {"status": "off"}
    if drums_mode != "off":
        from src.ml.feedpak_drums_and_keys import transcribe_feedback_drum_tab

        d_stem = (
            Path(sep_stems_map["drums"])
            if isinstance(sep_stems_map, dict) and "drums" in sep_stems_map
            else None
        )
        drums_report = transcribe_feedback_drum_tab(
            d_stem, mix_wav, export_duration, mode=drums_mode
        )
        if drums_report.get("drum_tab"):
            sidecar_blobs["drum_tab.json"] = json.dumps(
                drums_report["drum_tab"], separators=(",", ":")
            ).encode("utf-8")
            arrangements_manifest.append(
                {
                    "id": "drums",
                    "name": "Drums",
                    "type": "drums",
                    "drum_tab": "drum_tab.json",
                }
            )

    piano_report: dict[str, Any] = {"status": "off"}
    if piano_mode != "off":
        from src.ml.feedpak_drums_and_keys import transcribe_feedback_piano_arrangement

        p_stem = (
            Path(sep_stems_map["piano"])
            if isinstance(sep_stems_map, dict) and "piano" in sep_stems_map
            else None
        )
        g_stem = (
            Path(sep_stems_map["guitar"])
            if isinstance(sep_stems_map, dict) and "guitar" in sep_stems_map
            else target_wav
        )
        piano_report = transcribe_feedback_piano_arrangement(
            p_stem, mix_wav, g_stem, beats, sections, export_duration, mode=piano_mode
        )
        if piano_report.get("arrangement"):
            extra_arrangements["arrangements/piano.json"] = piano_report["arrangement"]
            arrangements_manifest.append(
                {
                    "id": "piano",
                    "name": "Keys",
                    "type": "piano",
                    "file": "arrangements/piano.json",
                }
            )

    state.karaoke_report = karaoke_report
    state.sidecar_blobs = sidecar_blobs
