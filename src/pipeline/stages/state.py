"""Request and ordered stage handoffs for specialist charting."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from src.pipeline.contracts import AudioInput, StemBundle
from src.pipeline.registry import current_pipeline


@dataclass(frozen=True, kw_only=True)
class SongRequest:
    """Options shared by the stages of one chart job."""

    audio_path: Path
    work_dir: Path
    title: str
    artist: str
    output_dir: Path | None
    cover_path: Path | None
    album: str | None
    year: int | None
    track: int | None
    disc: int | None
    genres: list[str] | None
    stem_mode: str
    include_notation: bool
    karaoke_mode: str
    lrc_path: Path | None
    drums_mode: str
    piano_mode: str
    looper_mode: str
    melody_mode: str
    force_tuning: str | None
    compact_grips: bool
    natural_chords: bool
    simplify_impossible_clusters: bool
    unify_motifs: bool
    use_demucs: bool
    separator: str
    lead_rhythm_sep: str
    use_yourmt3: bool
    corroborator: str | None
    muscriptor_model: str
    stage1_backend: str
    stage1_prob_fusion: bool
    audiofret_ckpt: Path | None
    resolved_qa_mode: str
    vision_review: bool
    deep_local_polish: bool
    adjudicate_techniques: bool
    enable_frontier_packet: bool
    vlm_base_url: str
    jury_base_url: str | None
    sync_feedback: bool


class SongState:
    """Artifacts populated in stage order for a single chart job."""

    audio: AudioInput
    stems: StemBundle
    data_44k: np.ndarray
    sr: int
    duration: float
    mix_wav: Path
    target_wav: Path
    rhythm_wav: Path
    backing_wav: Path | None
    loop_report: dict[str, Any]
    lead_rhythm_report: dict[str, Any]
    separator_used: str
    sep_stems_map: dict[str, str] | None
    lead_sep_audio: np.ndarray | None
    rhythm_sep_audio: np.ndarray | None
    target_audio: np.ndarray
    tuning_info: dict[str, Any]
    open_midi: list[int]
    capo_val: int
    tuning_offsets: list[int]
    aux_cands: list[tuple[float, float, int, float]]
    bpm: float
    beat_times: list[float]
    corr_notes: list[dict[str, Any]]
    corroborator_meta: dict[str, Any]
    is_muscriptor_corr: bool
    secondary_corroborator_meta: dict[str, Any]
    corroborated_events: list[tuple[float, int]] | None
    tart_receipt: dict[str, Any]
    raw_notes: list[dict[str, Any]]
    eff_open_midi: list[int]
    refined_notes: list[dict[str, Any]]
    ref_report: dict[str, Any]
    melody_report: dict[str, Any]
    paired_guide_audio: bool
    playback_mix_wav: Path
    beats: list[dict]
    meter_map: dict[str, Any]
    vlm_audit: list[dict]
    vlm_model: str | None
    rendered_sheets: list[Path]
    sheets_dir: Path
    sustain_recovery: dict[str, Any]
    grip_review: dict[str, dict]
    export_duration: float
    intervals_before: list[tuple[float, float]]
    intro_and_sustain_review: dict[str, Any]
    vocals: str | None
    vocal_octave_review: dict[str, object]
    frontier_packet_path: Path | None
    frontier_packet: dict[str, Any] | None
    anchors: list[dict]
    sections: list[dict]
    structure_meta: dict[str, Any]
    tones: list[dict]
    dd_levels: list[dict]
    lead_tone_block: dict[str, Any] | None
    playable_arrangements: list[dict[str, Any]]
    lead_json: dict[str, Any]
    musicxml_path: Path | None
    ogg_dir: Path
    stems_manifest: list[dict[str, Any]]
    ogg_files: list[str]
    studio_stems: list[tuple[str, str]]
    arrangements_manifest: list[dict]
    extra_arrangements: dict[str, dict]
    bass_meta: dict[str, Any] | None
    keyboard_review: dict[str, object]
    sidecar_blobs: dict[str, bytes]
    karaoke_report: dict[str, Any]
    manifest: dict[str, Any]
    feedpak_path: Path | None
    rhythm_listening: dict[str, object]
    qa_completion: dict[str, Any]

    def __init__(
        self, request: SongRequest, callback: Callable[[str], None] | None
    ) -> None:
        self.export_diagnostics: dict[str, dict] = {}
        self.timing_sync: dict[str, Any] = {"status": "not_requested"}
        self.additional_artifacts: dict[str, Path] = {}
        self.request = request
        self._callback = callback
        self.config, self.registry = current_pipeline()

    def progress(self, stage: str) -> None:
        """Report a stable workflow stage name."""
        if self._callback is not None:
            self._callback(stage)
