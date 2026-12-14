"""Specialist export stage helpers."""

from __future__ import annotations

from src.packaging.publication import deliver_chart
import os

from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from src.audio.long_audio_splitter import sanitize_filename_component
from src.config import PROJECT_ROOT as REPO_ROOT
from src.ml.chart_arrangement_enhancer import (
    build_guitarless_backing_audio,
)
from src.pipeline.contracts import RefinedArrangementBundle
from src.pipeline.qa_status import (
    describe_qa_completion,
)
from src.pipeline.stages.ingest import discover_cover_artwork
from src.pipeline.stages.playback import _encode_ogg, _make_preview
from src.pipeline.stages.preview import _write_studio_html
from src.pipeline.stages.state import SongState

FEEDBACK_LIB_DIR = Path.home() / ".local" / "share" / "feedback" / "library"


def encode_playback(state: SongState) -> None:
    """Prepare playback stems and preview audio."""
    backing_wav = state.backing_wav
    data_44k = state.data_44k
    duration = state.duration
    paired_guide_audio = state.paired_guide_audio
    playback_mix_wav = state.playback_mix_wav
    sep_stems_map = state.sep_stems_map
    sr = state.sr
    stem_mode = state.request.stem_mode
    target_audio = state.target_audio
    target_wav = state.target_wav
    work_dir = state.request.work_dir

    if backing_wav is None or not backing_wav.is_file():
        minus_one_audio, _backing_meta = build_guitarless_backing_audio(
            data_44k,
            target_audio,
            stems_map=sep_stems_map,
            sample_rate=sr,
        )
        backing_wav = work_dir / "backing_no_guitar.wav"
        sf.write(str(backing_wav), minus_one_audio, sr, subtype="FLOAT")

    ogg_dir = work_dir / "ogg_stems"
    ogg_dir.mkdir(exist_ok=True)
    playback_quality = 9 if paired_guide_audio else 5
    _encode_ogg(playback_mix_wav, ogg_dir / "full.ogg", quality=playback_quality)
    _encode_ogg(target_wav, ogg_dir / "guitar.ogg", quality=playback_quality)
    _make_preview(playback_mix_wav, ogg_dir / "preview.ogg", duration)
    stems_manifest: list[dict[str, Any]] = [
        {"id": "full", "file": "stems/full.ogg"},
        {"id": "guitar", "file": "stems/guitar.ogg", "default": True, "name": "Guitar"},
    ]
    ogg_files = ["full.ogg", "guitar.ogg", "preview.ogg"]
    studio_stems = [
        (target_wav.name, "Isolated Lead / Guitar"),
        (playback_mix_wav.name, "Full Mix"),
    ]
    multitrack_encoded = False
    if (
        stem_mode == "multitrack"
        and not paired_guide_audio
        and isinstance(sep_stems_map, dict)
    ):
        stem_display_names = {
            "bass": "Bass",
            "drums": "Drums",
            "vocals": "Vocals",
            "piano": "Keys",
            "other": "Other",
        }
        for sid, display_name in stem_display_names.items():
            raw_stem = sep_stems_map.get(sid)
            if not raw_stem:
                continue
            sp = Path(raw_stem)
            if not sp.is_file():
                continue
            s_data, _ = sf.read(str(sp), dtype="float32")
            if s_data.size == 0:
                continue
            s_rms = float(np.sqrt(np.mean(np.square(s_data, dtype=np.float64))))
            s_peak = float(np.max(np.abs(s_data)))
            s_rms_db = 20.0 * float(np.log10(max(s_rms, 1e-6)))
            s_peak_db = 20.0 * float(np.log10(max(s_peak, 1e-6)))
            if s_rms_db < -60.0 and s_peak_db < -45.0:
                continue
            out_ogg = f"{sid}.ogg"
            _encode_ogg(sp, ogg_dir / out_ogg)
            stems_manifest.append(
                {"id": sid, "file": f"stems/{out_ogg}", "name": display_name}
            )
            ogg_files.append(out_ogg)
            multitrack_encoded = True

    if not multitrack_encoded and backing_wav is not None and backing_wav.is_file():
        _encode_ogg(backing_wav, ogg_dir / "backing.ogg", quality=playback_quality)
        stems_manifest.append({"id": "backing", "file": "stems/backing.ogg"})
        ogg_files.append("backing.ogg")
        studio_stems.append((backing_wav.name, "Band Backing (No Lead Guitar)"))

    state.ogg_dir = ogg_dir
    state.ogg_files = ogg_files
    state.stems_manifest = stems_manifest
    state.studio_stems = studio_stems


def publish_artifacts(state: SongState) -> None:
    """Publish the validated package with song metadata."""
    album = state.request.album
    arrangements_manifest = state.arrangements_manifest
    artist = state.request.artist
    audio_path = state.request.audio_path
    cover_path = state.request.cover_path
    disc = state.request.disc
    export_duration = state.export_duration
    extra_arrangements = state.extra_arrangements
    genres = state.request.genres
    karaoke_report = state.karaoke_report
    lead_json = state.lead_json
    ogg_dir = state.ogg_dir
    ogg_files = state.ogg_files
    output_dir = state.request.output_dir
    sidecar_blobs = state.sidecar_blobs
    stems_manifest = state.stems_manifest
    title = state.request.title
    track = state.request.track
    year = state.request.year

    from src.formatting.feedpak_metadata import resolve_rich_song_metadata

    rich_meta = resolve_rich_song_metadata(
        audio_path,
        title=title,
        artist=artist,
        album=album,
        year=year,
        track=track,
        disc=disc,
        genres=genres,
    )
    cover_info = discover_cover_artwork(audio_path, cover_path)
    manifest: dict[str, Any] = {
        "title": title,
        "artist": artist,
        "album": rich_meta.get("album", "TART Lead Chart"),
        "duration": export_duration,
        "stems": stems_manifest,
        "arrangements": arrangements_manifest,
        "year": rich_meta.get("year", 2026),
        "feedpak_version": "1.2.0",
        "preview": "stems/preview.ogg",
        "song_timeline": "song_timeline.json",
    }
    for meta_key in ("track", "disc", "genres", "authors", "mbid", "isrc"):
        if meta_key in rich_meta:
            manifest[meta_key] = rich_meta[meta_key]
    if "keys.json" in sidecar_blobs:
        manifest["keys"] = "keys.json"
    if "lyrics.json" in sidecar_blobs:
        manifest["lyrics"] = "lyrics.json"
        if karaoke_report.get("lyrics_source"):
            manifest["lyrics_source"] = karaoke_report["lyrics_source"]
    if "vocal_pitch.json" in sidecar_blobs:
        manifest["vocal_pitch"] = "vocal_pitch.json"
    if "drum_tab.json" in sidecar_blobs:
        manifest["drum_tab"] = "drum_tab.json"
    if cover_info is not None:
        cover_arcname, cover_bytes = cover_info
        manifest["cover"] = cover_arcname
        sidecar_blobs[cover_arcname] = cover_bytes
    safe_stem = sanitize_filename_component(
        f"{artist} - {title} (TART Lead)", max_len=160
    )
    out_dir = Path(output_dir) if output_dir is not None else (REPO_ROOT / "output")
    out_dir.mkdir(parents=True, exist_ok=True)
    bundle = RefinedArrangementBundle(
        title,
        artist,
        export_duration,
        state.beats,
        state.playable_arrangements,
        meter=state.meter_map,
        manifest=manifest,
        arrangement_documents={
            "arrangements/lead.json": lead_json,
            **extra_arrangements,
        },
        stems={f"stems/{fname}": ogg_dir / fname for fname in ogg_files},
        sidecars=sidecar_blobs,
        stem_name=safe_stem,
    )
    state.feedpak_path = None
    for name in state.config.exporters:
        if name == "musicxml":
            continue
        artifact = state.registry.resolve("exporter", name).export(
            bundle, out_dir, state.config
        )
        if (
            artifact.format != name
            or not artifact.path.is_file()
            or not artifact.path.resolve().is_relative_to(out_dir.resolve())
        ):
            raise ValueError(f"Invalid artifact returned by {name}")
        if name == "feedpak":
            state.feedpak_path = artifact.path
        else:
            state.additional_artifacts[name] = artifact.path
            if artifact.diagnostics:
                state.export_diagnostics[name] = artifact.diagnostics
    state.manifest = manifest


def finish_export(state: SongState) -> None:
    """Publish the local preview and finish the QA receipt."""
    artist = state.request.artist
    beats = state.beats
    duration = state.duration
    feedpak_path = state.feedpak_path
    refined_notes = state.refined_notes
    resolved_qa_mode = state.request.resolved_qa_mode
    studio_stems = state.studio_stems
    sync_feedback = state.request.sync_feedback
    title = state.request.title
    vlm_audit = state.vlm_audit
    vlm_model = state.vlm_model
    vocal_octave_review = state.vocal_octave_review
    work_dir = state.request.work_dir

    _write_studio_html(
        refined_notes,
        beats,
        title,
        artist,
        duration,
        studio_stems,
        work_dir / "listen.html",
    )
    qa_completion = describe_qa_completion(
        resolved_qa_mode, local_model=vlm_model, audit=vlm_audit
    )
    from src.pipeline.qa_status import bind_local_review

    bind_local_review(
        qa_completion,
        feedpak_path,
        vlm_audit,
        vision=state.request.vision_review,
        deep=state.request.deep_local_polish,
        techniques=state.request.adjudicate_techniques,
    )
    if vocal_octave_review.get("status") == "screened":
        warn_list = vocal_octave_review.get("warnings")
        qa_completion["vocal_octave_warning_count"] = (
            len(warn_list) if isinstance(warn_list, list) else 0
        )
    listening = vocal_octave_review.get("listening")
    if isinstance(listening, dict) and "status" in listening:
        qa_completion["vocal_octave_listening_status"] = listening["status"]

    if sync_feedback:
        if feedpak_path is None:
            raise ValueError("Delivery requires a FeedPak")
        deliver_chart(
            feedpak_path,
            qa_completion,
            Path(os.environ.get("FEEDBACK_LIBRARY_DIR") or FEEDBACK_LIB_DIR),
        )
    state.qa_completion = qa_completion
