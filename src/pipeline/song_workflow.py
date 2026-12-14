"""Shared specialist song charting workflow for CLI and application jobs."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from src.audio.long_audio_splitter import FFMPEG_FALLBACK as FFMPEG_FALLBACK
from src.pipeline.chart_options import (
    DEFAULT_MUSCRIPTOR_SELECTION,
)
from src.pipeline.chart_options import (
    VALID_QA_MODES as VALID_QA_MODES,
)
from src.pipeline.registry import current_pipeline
from src.pipeline.stages.arrangements import arrange_melody, build_lead_arrangement
from src.pipeline.stages.companions import build_companion_arrangements
from src.pipeline.stages.enrichments import add_sidecar_arrangements
from src.pipeline.stages.export import encode_playback, finish_export, publish_artifacts
from src.pipeline.stages.ingest import (
    check_phase_a_vram_preflight as check_phase_a_vram_preflight,
)
from src.pipeline.stages.ingest import discover_cover_artwork as discover_cover_artwork
from src.pipeline.stages.ingest import (
    ensure_phase_a_work_dir_identity as ensure_phase_a_work_dir_identity,
)
from src.pipeline.stages.ingest import prepare_audio
from src.pipeline.stages.qa_packets import publish_listening_packets
from src.pipeline.stages.qa_policy import (
    build_frontier_qa_packet as build_frontier_qa_packet,
)
from src.pipeline.stages.qa_policy import resolve_qa_mode as resolve_qa_mode
from src.pipeline.stages.qa_review import review_final_notes, review_voicings
from src.pipeline.stages.refinement import finalize_notes, refine_draft
from src.pipeline.stages.report import write_chart_report
from src.pipeline.stages.separation import separate_parts
from src.pipeline.stages.state import SongRequest, SongState
from src.pipeline.stages.transcription import (
    extract_secondary_corroborated_events as extract_secondary_corroborated_events,
)
from src.pipeline.stages.transcription import transcribe_notes
from src.utils.gpu_lock import CrossProcessGPULock


def chart_song(
    audio_path: Path,
    *,
    work_dir: Path,
    title: str,
    artist: str,
    output_dir: Path | None = None,
    cover_path: Path | None = None,
    album: str | None = None,
    year: int | None = None,
    track: int | None = None,
    disc: int | None = None,
    genres: list[str] | None = None,
    stem_mode: str = "multitrack",
    include_notation: bool = True,
    karaoke_mode: str = "off",
    lrc_path: Path | None = None,
    drums_mode: str = "off",
    piano_mode: str = "off",
    looper_mode: str = "auto",
    melody_mode: str = "adaptive",
    force_tuning: str | None = None,
    compact_grips: bool = False,
    natural_chords: bool = False,
    simplify_impossible_clusters: bool = False,
    unify_motifs: bool = False,
    use_demucs: bool = True,
    separator: str = "auto",
    lead_rhythm_sep: str = "auto",
    use_yourmt3: bool = True,
    corroborator: str | None = None,
    muscriptor_model: str = DEFAULT_MUSCRIPTOR_SELECTION,
    stage1_backend: str = "tart",
    stage1_prob_fusion: bool = False,
    audiofret_ckpt: Path | None = None,
    qa_mode: str | None = None,
    vision_review: bool = False,
    deep_local_polish: bool = False,
    adjudicate_techniques: bool = False,
    vlm_base_url: str = "http://127.0.0.1:8080/v1",
    jury_base_url: str | None = None,
    sync_feedback: bool = False,
    force_gpu_lock: bool = False,
    progress_callback: Callable[[str], None] | None = None,
) -> dict:
    """Run the full Lead/Solo transcription, spectrogram refinement, VLM QA, and packaging."""
    (
        resolved_qa_mode,
        vision_review,
        deep_local_polish,
        adjudicate_techniques,
        enable_frontier_packet,
    ) = resolve_qa_mode(
        qa_mode,
        vision_review=vision_review,
        deep_local_polish=deep_local_polish,
        adjudicate_techniques=adjudicate_techniques,
    )
    if melody_mode not in ("adaptive", "instrument", "vocal", "spotlight"):
        raise ValueError(f"Unsupported melody mode: {melody_mode}")
    config, registry = current_pipeline()
    stage1_backend = config.pitch_transcriber or stage1_backend
    if not registry.contains("pitch_transcriber", stage1_backend):
        raise ValueError(f"Unsupported Stage-1 backend: {stage1_backend}")
    if stage1_backend == "muscriptor_lora" and stage1_prob_fusion:
        raise ValueError("Stage-1 probability fusion requires the TART backend")
    gpu_lock = CrossProcessGPULock(f"chart_song:{title[:40]}", force=force_gpu_lock)
    gpu_lock.acquire()
    try:
        return _chart_song_locked(
            SongRequest(
                audio_path=audio_path,
                work_dir=work_dir,
                title=title,
                artist=artist,
                output_dir=output_dir,
                cover_path=cover_path,
                album=album,
                year=year,
                track=track,
                disc=disc,
                genres=genres,
                stem_mode=stem_mode,
                include_notation=include_notation,
                karaoke_mode=karaoke_mode,
                lrc_path=lrc_path,
                drums_mode=drums_mode,
                piano_mode=piano_mode,
                looper_mode=looper_mode,
                melody_mode=melody_mode,
                force_tuning=force_tuning,
                compact_grips=compact_grips,
                natural_chords=natural_chords,
                simplify_impossible_clusters=simplify_impossible_clusters,
                unify_motifs=unify_motifs,
                use_demucs=use_demucs,
                separator=separator,
                lead_rhythm_sep=lead_rhythm_sep,
                use_yourmt3=use_yourmt3,
                corroborator=corroborator,
                muscriptor_model=muscriptor_model,
                stage1_backend=stage1_backend,
                stage1_prob_fusion=stage1_prob_fusion,
                audiofret_ckpt=audiofret_ckpt,
                resolved_qa_mode=resolved_qa_mode,
                vision_review=vision_review,
                deep_local_polish=deep_local_polish,
                adjudicate_techniques=adjudicate_techniques,
                enable_frontier_packet=enable_frontier_packet,
                vlm_base_url=vlm_base_url,
                jury_base_url=jury_base_url,
                sync_feedback=sync_feedback,
            ),
            progress_callback,
        )
    finally:
        gpu_lock.release()


def _chart_song_locked(
    request: SongRequest, progress_callback: Callable[[str], None] | None
) -> dict:
    """Run the specialist stages while holding the caller’s GPU lock."""
    state = SongState(request, progress_callback)
    prepare_audio(state)
    separate_parts(state)
    transcribe_notes(state)
    refine_draft(state)
    arrange_melody(state)
    review_voicings(state)
    finalize_notes(state)
    review_final_notes(state)
    build_lead_arrangement(state)
    encode_playback(state)
    build_companion_arrangements(state)
    add_sidecar_arrangements(state)
    publish_artifacts(state)
    publish_listening_packets(state)
    finish_export(state)
    return write_chart_report(state)
