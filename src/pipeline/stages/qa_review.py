"""Specialist qa review stage helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from src.ml.visual_chart_reviewer import (
    adjudicate_techniques_audio_vision,
    apply_vision_jury_voicing_resolutions,
    deep_local_audio_vision_polish,
    discover_local_vlm_model,
    render_two_lane_review_sheet,
    resolve_split_queue_with_vision_jury,
    review_sheet_with_local_vlm,
    verify_and_apply_vlm_edits,
)
from src.pipeline.stages.qa_policy import build_frontier_qa_packet
from src.pipeline.stages.state import SongState


def review_voicings(state: SongState) -> None:
    """Render review sheets and apply optional local QA."""
    adjudicate_techniques = state.request.adjudicate_techniques
    artist = state.request.artist
    aux_cands = state.aux_cands
    beats = state.beats
    deep_local_polish = state.request.deep_local_polish
    duration = state.duration
    eff_open_midi = state.eff_open_midi
    jury_base_url = state.request.jury_base_url
    refined_notes = state.refined_notes
    sr = state.sr
    target_audio = state.target_audio
    title = state.request.title
    vision_review = state.request.vision_review
    vlm_base_url = state.request.vlm_base_url
    work_dir = state.request.work_dir
    progress = state.progress

    sheets_dir = work_dir / "visual_sheets"
    sheets_dir.mkdir(exist_ok=True)
    if vision_review or deep_local_polish or adjudicate_techniques:
        from src.ml.yourmt3_transcriber import unload_yourmt3_model
        from src.utils.device import release_accelerator_cache

        unload_yourmt3_model()
        release_accelerator_cache()
    progress("qa_start")
    vlm_audit: list[dict] = []
    vlm_model = (
        discover_local_vlm_model(vlm_base_url)
        if (vision_review or deep_local_polish or adjudicate_techniques)
        else None
    )
    combined_splits: list[dict] = []
    if deep_local_polish and vlm_model:
        refined_notes, deep_report = deep_local_audio_vision_polish(
            refined_notes,
            target_audio,
            sr,
            0.0,
            duration,
            sheets_dir / "deep_polish",
            auxiliary_candidates=aux_cands,
            open_midi=eff_open_midi,
            base_url=vlm_base_url,
            model_id=vlm_model,
            window_sec=4.0,
            n_votes=3,
            min_votes=2,
            enable_task_a=False,
            enable_ab_voicing=True,
            attach_audio=True,
        )
        vlm_audit.append(deep_report)
        combined_splits.extend(deep_report.get("split_jury_queue") or [])
    if vlm_model and (deep_local_polish or adjudicate_techniques):
        if adjudicate_techniques:
            refined_notes, tech_report = adjudicate_techniques_audio_vision(
                refined_notes,
                target_audio,
                sr,
                0.0,
                duration,
                sheets_dir / "technique_audit",
                open_midi=eff_open_midi,
                base_url=vlm_base_url,
                model_id=vlm_model,
                n_votes=3,
                min_votes=2,
                attach_audio=True,
            )
            vlm_audit.append({"technique_adjudication": tech_report})
            combined_splits.extend(tech_report.get("split_jury_queue") or [])
        merged_queue_path = work_dir / "split_jury_queue.json"
        merged_queue_path.write_text(
            json.dumps(combined_splits, indent=2), encoding="utf-8"
        )
        if jury_base_url and combined_splits:
            jury_model = discover_local_vlm_model(jury_base_url)
            if jury_model:
                jury_res = resolve_split_queue_with_vision_jury(
                    combined_splits,
                    base_url=jury_base_url,
                    model_id=jury_model,
                    second_votes=2,
                    allowed_tasks=("task_b", "task_c"),
                    enable_thinking=False,
                )
                refined_notes, jury_applied = apply_vision_jury_voicing_resolutions(
                    refined_notes, jury_res["resolutions"]
                )
                vlm_audit.append(
                    {
                        "phase_c_jury": {
                            "model_id": jury_model,
                            "resolved_count": jury_res["resolved_count"],
                            "flipped_count": jury_res["flipped_count"],
                            "applied_count": jury_applied,
                        }
                    }
                )
    rendered_sheets: list[Path] = []
    if vision_review or not (deep_local_polish and vlm_model):
        step_sec = 16.0
        for idx, t0 in enumerate(np.arange(0.0, duration, step_sec)):
            t1 = min(duration, float(t0) + step_sec)
            if not any(float(t0) <= float(n["t"]) < t1 for n in refined_notes):
                continue
            sheet_png = sheets_dir / f"sheet_{idx:02d}_{int(t0)}s_{int(t1)}s.png"
            w_notes = render_two_lane_review_sheet(
                refined_notes,
                target_audio,
                sr,
                float(t0),
                t1,
                sheet_png,
                open_midi=eff_open_midi,
                beats=beats,
                title=f"{artist} — {title} (Lead)",
            )
            if sheet_png.is_file():
                rendered_sheets.append(sheet_png)
            if vision_review and vlm_model and w_notes:
                vlm_res = review_sheet_with_local_vlm(
                    sheet_png,
                    w_notes,
                    base_url=vlm_base_url,
                    model_id=vlm_model,
                    open_midi=eff_open_midi,
                )
                refined_notes, gate_res = verify_and_apply_vlm_edits(
                    refined_notes,
                    w_notes,
                    vlm_res,
                    target_audio,
                    sr,
                    open_midi=eff_open_midi,
                )
                vlm_audit.append(
                    {
                        "window": [float(t0), t1],
                        "summary": vlm_res.get("summary", ""),
                        "accepted": gate_res["accepted"],
                        "rejected": gate_res["rejected"],
                    }
                )

    state.refined_notes = refined_notes
    state.rendered_sheets = rendered_sheets
    state.sheets_dir = sheets_dir
    state.vlm_audit = vlm_audit
    state.vlm_model = vlm_model


def review_final_notes(state: SongState) -> None:
    """Review finalized attacks, sustains and vocal pitch."""
    artist = state.request.artist
    beats = state.beats
    compact_grips = state.request.compact_grips
    data_44k = state.data_44k
    deep_local_polish = state.request.deep_local_polish
    duration = state.duration
    eff_open_midi = state.eff_open_midi
    enable_frontier_packet = state.request.enable_frontier_packet
    export_duration = state.export_duration
    grip_review = state.grip_review
    intervals_before = state.intervals_before
    natural_chords = state.request.natural_chords
    refined_notes = state.refined_notes
    rendered_sheets = state.rendered_sheets
    resolved_qa_mode = state.request.resolved_qa_mode
    sep_stems_map = state.sep_stems_map
    sheets_dir = state.sheets_dir
    sr = state.sr
    sustain_recovery = state.sustain_recovery
    target_audio = state.target_audio
    title = state.request.title
    vlm_audit = state.vlm_audit
    vlm_model = state.vlm_model
    work_dir = state.request.work_dir

    from src.ml.intro_and_sustain_review import (
        load_stems_audio_map,
        review_intro_and_sustained_coverage,
    )

    loaded_review_stems = load_stems_audio_map(sep_stems_map)

    def _loaded_stem_arr(role_key: str) -> np.ndarray | None:
        item = loaded_review_stems.get(role_key)
        return item[0] if item is not None else None

    intro_and_sustain_review = review_intro_and_sustained_coverage(
        refined_notes,
        sample_rate=sr,
        duration=export_duration,
        open_midi=eff_open_midi,
        guitar_audio=_loaded_stem_arr("guitar")
        if "guitar" in loaded_review_stems
        else target_audio,
        bass_audio=_loaded_stem_arr("bass"),
        mix_audio=data_44k,
        drums_audio=_loaded_stem_arr("drums"),
        vocals_audio=_loaded_stem_arr("vocals"),
        piano_audio=_loaded_stem_arr("piano"),
        other_audio=_loaded_stem_arr("other"),
    )
    intro_and_sustain_review["sustain_recovery"] = sustain_recovery
    if sustain_recovery.get("extended_count", 0) > 0:
        intro_and_sustain_review["auto_edits_applied"] = True
    vocals = sep_stems_map.get("vocals") if sep_stems_map else None
    vocal_octave_review: dict[str, object] = {
        "status": "not_requested",
        "qa_completed": False,
    }
    if resolved_qa_mode != "none":
        from src.ml.vocal_octave_review import review_chart_vocal_octaves

        try:
            backing_paths = tuple(
                Path(sep_stems_map[name])
                for name in ("guitar", "bass", "piano", "other")
                if sep_stems_map and sep_stems_map.get(name)
            )
            vocal_octave_review = review_chart_vocal_octaves(
                refined_notes,
                Path(vocals) if vocals else None,
                duration=export_duration,
                sample_rate=sr,
                backing_paths=backing_paths,
            )
        except (OSError, ValueError, sf.LibsndfileError) as exc:
            print(f"[Vocal octave review] Unavailable: {exc}")
            vocal_octave_review = {"status": "unavailable", "qa_completed": False}
    intervals_changed = intervals_before != sorted(
        (n["t"], n["d"]) for n in refined_notes
    )

    if (
        enable_frontier_packet
        and (intervals_changed or (deep_local_polish and vlm_model))
    ) or (
        (compact_grips or natural_chords)
        and (
            grip_review.get("lead", {}).get("edits")
            or grip_review.get("lead", {}).get("simplified_clusters")
            or grip_review.get("lead", {}).get("pending_cluster_reviews")
        )
    ):
        rendered_sheets.clear()
        step_sec = 16.0
        for idx, t0 in enumerate(np.arange(0.0, duration, step_sec)):
            t1 = min(duration, float(t0) + step_sec)
            if not any(float(t0) <= float(n["t"]) < t1 for n in refined_notes):
                continue
            sheet_png = sheets_dir / f"sheet_{idx:02d}_{int(t0)}s_{int(t1)}s.png"
            render_two_lane_review_sheet(
                refined_notes,
                target_audio,
                sr,
                float(t0),
                t1,
                sheet_png,
                open_midi=eff_open_midi,
                beats=beats,
                title=f"{artist} — {title} (Lead)",
            )
            if sheet_png.is_file():
                rendered_sheets.append(sheet_png)

    frontier_packet_path: Path | None = None
    frontier_packet: dict[str, Any] | None = None
    if enable_frontier_packet:
        frontier_packet = build_frontier_qa_packet(
            refined_notes,
            open_midi=eff_open_midi,
            sheet_paths=rendered_sheets,
            duration=export_duration,
            title=title,
            artist=artist,
            qa_mode=resolved_qa_mode,
            grip_review=grip_review,
            intro_and_sustain_review=intro_and_sustain_review,
        )
        frontier_packet_path = work_dir / "frontier_qa_packet.json"
        vlm_audit.append(
            {
                "frontier_escalation": {
                    "packet": str(frontier_packet_path),
                    "muddy_wound_count": frontier_packet["muddy_wound_count"],
                    "large_jump_count": frontier_packet["large_jump_count"],
                    "review_sheets": len(rendered_sheets),
                }
            }
        )

    state.frontier_packet = frontier_packet
    state.frontier_packet_path = frontier_packet_path
    state.intro_and_sustain_review = intro_and_sustain_review
    state.vocal_octave_review = vocal_octave_review
    state.vocals = vocals
