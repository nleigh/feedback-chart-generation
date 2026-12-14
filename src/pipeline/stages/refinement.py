"""Specialist refinement stage helpers."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import soundfile as sf

from src.ml.chart_arrangement_enhancer import (
    transcribe_loop_build_intro_notes,
)
from src.ml.lead_tab_refiner import (
    refine_lead_tab,
    viterbi_decode_fretboard,
)
from src.ml.tab_note_utils import (
    enforce_capo_physical_fret_limit,
    finalize_arrangement_notes,
    note_dur,
    note_time,
)
from src.pipeline.contracts import PipelineConfig, StemBundle, TranscriptionDraft
from src.pipeline.stages.state import SongState


class ViterbiFretDecoder:
    """Decode pitches using Viterbi, optionally guided by AudioFret."""

    def __init__(self, name: str) -> None:
        self.name = name

    def decode(
        self,
        draft: TranscriptionDraft,
        stems: StemBundle,
        work_dir: Path,
        config: PipelineConfig,
    ) -> list[dict[str, Any]]:
        """Choose string and fret positions on the effective tuning."""
        return viterbi_decode_fretboard(
            draft.as_notes(),
            config.open_midi,
            audiofret_prior_weight=0.0 if self.name == "viterbi_only" else 1.15,
        )


class GuitarTechniqueClassifier:
    """Tag guitar articulations using the existing acoustic detector."""

    def __init__(self, name: str) -> None:
        self.name = name

    def classify(
        self, notes: list[dict[str, Any]], stems: StemBundle
    ) -> list[dict[str, Any]]:
        """Run the selected acoustic or acoustic-plus-neural classifier."""
        return self.classify_tuned(notes, stems, (40, 45, 50, 55, 59, 64))[0]

    def classify_tuned(
        self, notes: list[dict[str, Any]], stems: StemBundle, open_midi: tuple[int, ...]
    ) -> tuple[list[dict[str, Any]], dict[str, int]]:
        """Run articulation detection using the arrangement's effective tuning."""
        from src.ml.technique_detector import detect_guitar_techniques

        audio, rate = sf.read(stems.guitar, dtype="float32", always_2d=True)
        return detect_guitar_techniques(
            notes,
            audio,
            int(rate),
            open_midi=open_midi,
            enable_neural_head=self.name == "neural_mlp",
        )


def refine_draft(state: SongState) -> None:
    """Decode the draft and restore the looper build."""
    aux_cands = state.aux_cands
    capo_val = state.capo_val
    corr_notes = state.corr_notes
    corroborated_events = state.corroborated_events
    data_44k = state.data_44k
    is_muscriptor_corr = state.is_muscriptor_corr
    lead_sep_audio = state.lead_sep_audio
    loop_report = state.loop_report
    open_midi = state.open_midi
    raw_notes = state.raw_notes
    rhythm_sep_audio = state.rhythm_sep_audio
    sep_stems_map = state.sep_stems_map
    sr = state.sr
    stage1_backend = state.config.pitch_transcriber or state.request.stage1_backend
    target_audio = state.target_audio
    tart_receipt = state.tart_receipt
    progress = state.progress

    has_ft_stage1 = tart_receipt.get("identity", {}).get("finetuned_stage1", True)
    eff_open_midi = [int(p) + capo_val for p in open_midi]
    progress("refinement")
    decoder = state.registry.resolve("fret_decoder", state.config.fret_decoder)
    classifier = state.registry.resolve(
        "technique_classifier", state.config.technique_classifier
    )
    context = replace(state.config, open_midi=tuple(eff_open_midi), capo=capo_val)
    draft = TranscriptionDraft(source_notes=raw_notes)
    integrated_decoder = isinstance(decoder, ViterbiFretDecoder)
    integrated_classifier = (
        isinstance(classifier, GuitarTechniqueClassifier)
        and classifier.name == "neural_mlp"
        and integrated_decoder
    )
    if integrated_decoder:
        override: dict[str, Any] = (
            {"technique_head_path": state.config.technique_head_checkpoint}
            if state.config.technique_head_checkpoint is not None
            else {}
        )
        if any("string" not in note or "fret" not in note for note in raw_notes):
            raw_notes = decoder.decode(
                draft, state.stems, state.request.work_dir, context
            )
            state.raw_notes = raw_notes
        if decoder.name == "viterbi_only":
            raw_notes = [
                {key: value for key, value in note.items() if key != "audiofret_probs"}
                for note in raw_notes
            ]
        refined_notes, ref_report = refine_lead_tab(
            raw_notes,
            target_audio,
            sr,
            lead_audio=lead_sep_audio,
            rhythm_audio=rhythm_sep_audio,
            open_midi=eff_open_midi,
            extract_lead_only=False,
            auxiliary_candidates=aux_cands,
            use_spectrogram_gate=True,
            detect_techniques=integrated_classifier,
            corroborated_events=corroborated_events,
            muscriptor_notes=(
                corr_notes if is_muscriptor_corr and stage1_backend == "tart" else None
            ),
            onset_shift_sec=(
                0.0 if has_ft_stage1 or stage1_backend == "muscriptor_lora" else -0.010
            ),
            **override,
        )
    else:
        refined_notes = decoder.decode(
            draft, state.stems, state.request.work_dir, context
        )
        ref_report = {"output_note_count": len(refined_notes), "technique_counts": {}}
    if not integrated_classifier:
        if isinstance(classifier, GuitarTechniqueClassifier):
            refined_notes, counts = classifier.classify_tuned(
                refined_notes, state.stems, tuple(eff_open_midi)
            )
            ref_report["technique_counts"] = counts
        else:
            refined_notes = classifier.classify(refined_notes, state.stems)
    print(
        f"[Multi-Stage Refiner] {ref_report['output_note_count']} notes | {ref_report['technique_counts']}"
    )
    if loop_report.get("loop_detected"):
        refined_notes, loop_build_windows = transcribe_loop_build_intro_notes(
            refined_notes,
            data_44k,
            sr,
            open_midi=eff_open_midi,
            loop_report=loop_report,
            build_clean_audio=target_audio,
            stems_map=sep_stems_map,
        )
        loop_report["build_layer_windows"] = loop_build_windows
        print(
            f"[Looper Build-Up Play-Along] {len(loop_build_windows)} build layers -> "
            f"{len(refined_notes)} total notes"
        )

    state.eff_open_midi = eff_open_midi
    state.ref_report = ref_report
    state.refined_notes = refined_notes


def finalize_notes(state: SongState) -> None:
    """Finalize shared grip, sustain and bend coordinates."""
    capo_val = state.capo_val
    compact_grips = state.request.compact_grips
    duration = state.duration
    eff_open_midi = state.eff_open_midi
    melody_mode = state.request.melody_mode
    natural_chords = state.request.natural_chords
    ref_report = state.ref_report
    refined_notes = state.refined_notes
    simplify_impossible_clusters = state.request.simplify_impossible_clusters
    sr = state.sr
    target_audio = state.target_audio
    unify_motifs = state.request.unify_motifs

    from src.ml.intro_and_sustain_review import recover_truncated_note_sustains

    refined_notes, sustain_recovery = recover_truncated_note_sustains(
        refined_notes,
        target_audio,
        sr,
        open_midi=eff_open_midi,
    )

    grip_review: dict[str, dict] = {}
    if natural_chords:
        from src.ml.chord_playability import natural_guitar_notes

        refined_notes, grip_review["lead"] = natural_guitar_notes(
            refined_notes,
            tuple(eff_open_midi),
            capo=capo_val,
            allow_cluster_simplification=simplify_impossible_clusters,
        )
    elif compact_grips:
        from src.ml.chord_playability import compact_guitar_notes

        refined_notes, grip_review["lead"] = compact_guitar_notes(
            refined_notes, tuple(eff_open_midi)
        )
    if unify_motifs and refined_notes:
        from src.ml.motif_unifier import (
            solve_hand_physics_bottlenecks,
            unify_song_motifs,
        )

        refined_notes, motif_stats = unify_song_motifs(
            refined_notes, open_midi=eff_open_midi
        )
        refined_notes, bottleneck_fixes = solve_hand_physics_bottlenecks(
            refined_notes, open_midi=eff_open_midi
        )
        ref_report["motif_unification"] = {
            **motif_stats,
            "bottleneck_fixes": bottleneck_fixes,
        }

    if melody_mode == "spotlight":
        from src.ml.spotlight_arranger import (
            demud_high_wound_notes,
            lock_phrase_hand_box,
        )

        refined_notes, _ = demud_high_wound_notes(refined_notes, eff_open_midi)
        refined_notes, _ = lock_phrase_hand_box(refined_notes, eff_open_midi)

    export_duration = round(duration, 4)
    intervals_before = sorted((note_time(n), note_dur(n)) for n in refined_notes)
    refined_notes = enforce_capo_physical_fret_limit(
        refined_notes, eff_open_midi, capo_val
    )
    refined_notes = finalize_arrangement_notes(refined_notes, duration=export_duration)

    state.export_duration = export_duration
    state.grip_review = grip_review
    state.intervals_before = intervals_before
    state.refined_notes = refined_notes
    state.sustain_recovery = sustain_recovery
