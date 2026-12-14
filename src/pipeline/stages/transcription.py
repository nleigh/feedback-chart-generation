"""Specialist transcription stage helpers."""

from __future__ import annotations

from src.worker_paths import worker_path

import json
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from src.ml.lead_tab_refiner import (
    detect_tuning_and_capo_from_audio,
)
from src.pipeline.contracts import (
    NoteEvent,
    TranscriptionDraft,
)
from src.pipeline.stages.state import SongState


def extract_secondary_corroborated_events(
    aux_cands: Sequence[tuple[float, float, int, float]],
    *,
    work_dir: Path | None = None,
    kong_midi_path: Path | None = None,
) -> tuple[list[tuple[float, int]] | None, dict[str, Any]]:
    """Extract secondary (onset_sec, midi) corroboration events for MuScriptor-primary runs.

    Prefers an explicit or cached Stage-1 Kong MIDI when available, falling back
    to lightweight auxiliary note candidates so MuScriptor-LoRA primary runs
    receive symmetric corroboration during refiner pruning.
    """
    resolved_midi: Path | None = None
    if kong_midi_path is not None and kong_midi_path.is_file():
        resolved_midi = kong_midi_path
    elif work_dir is not None:
        direct_mid = work_dir / "kong_stage1_corroboration.mid"
        if direct_mid.is_file():
            resolved_midi = direct_mid
        else:
            cache_ptr = work_dir / "tart_run_tart" / "verified-cache.json"
            if cache_ptr.is_file():
                try:
                    receipt = json.loads(cache_ptr.read_text(encoding="utf-8"))
                    cand_dir = work_dir / "tart_run_tart" / str(receipt["directory"])
                    cand_mid = cand_dir / "tart.mid"
                    if cand_mid.is_file():
                        resolved_midi = cand_mid
                except (OSError, KeyError, TypeError, ValueError):
                    resolved_midi = None

    if resolved_midi is not None:
        try:
            import pretty_midi

            pm = pretty_midi.PrettyMIDI(str(resolved_midi))
            events = sorted(
                (round(float(n.start), 4), int(n.pitch))
                for inst in pm.instruments
                if not inst.is_drum
                for n in inst.notes
            )
            if events:
                return events, {
                    "backend": "kong_stage1_midi",
                    "midi_path": str(resolved_midi),
                    "note_count": len(events),
                }
        except Exception:
            pass

    if aux_cands:
        events = sorted((round(float(c[0]), 4), int(c[2])) for c in aux_cands)
        return events, {
            "backend": "aux_candidates",
            "midi_path": None,
            "note_count": len(events),
        }

    return None, {"backend": "none", "midi_path": None, "note_count": 0}


def transcribe_notes(state: SongState) -> None:
    """Collect pitch candidates and run the first transcription pass."""
    audiofret_ckpt = state.request.audiofret_ckpt or state.config.audiofret_checkpoint
    corroborator = state.config.corroborator or state.request.corroborator
    force_tuning = state.request.force_tuning
    lead_rhythm_report = state.lead_rhythm_report
    muscriptor_model = state.request.muscriptor_model
    rhythm_wav = state.rhythm_wav
    sr = state.sr
    stage1_backend = state.config.pitch_transcriber or state.request.stage1_backend
    stage1_prob_fusion = state.request.stage1_prob_fusion
    target_audio = state.target_audio
    target_wav = state.target_wav
    use_yourmt3 = state.request.use_yourmt3
    work_dir = state.request.work_dir
    progress = state.progress

    from src.ml.spotlight_arranger import resolve_forced_tuning

    forced_tuning_info = resolve_forced_tuning(force_tuning)
    if state.config.fixed_tuning is not None:
        from src.ml.guitar_acoustics import STANDARD_OPEN_MIDI

        known_open = list(state.config.fixed_tuning)
        forced_tuning_info = {
            "tuning_name": "corpus_annotation",
            "open_midi": known_open,
            "tuning_offsets": [
                p - std for p, std in zip(known_open, STANDARD_OPEN_MIDI)
            ],
            "capo": state.config.capo,
            "forced": True,
        }
    if forced_tuning_info is not None:
        tuning_info = forced_tuning_info
        open_midi = list(tuning_info["open_midi"])
        tuning_offsets = list(tuning_info["tuning_offsets"])
        capo_val = int(tuning_info.get("capo", 0))
        print(
            f"[Stage -1 Forced Tuning] {tuning_info['tuning_name']} "
            f"({open_midi}, capo={capo_val})"
        )
    else:
        tuning_info = detect_tuning_and_capo_from_audio(target_audio, sr)
        open_midi = list(tuning_info["open_midi"])
        tuning_offsets = list(tuning_info["tuning_offsets"])
        capo_val = int(tuning_info.get("capo", 0))
        print(
            f"[Stage -1 Auto-Tuning] {tuning_info['tuning_name']} "
            f"({open_midi}, capo={capo_val})"
        )

    cand_json = work_dir / "candidates.json"
    from src.pipeline.stem_cache import (
        candidate_inputs,
        verified_candidates,
        file_digest,
    )

    inputs = candidate_inputs(
        target_wav,
        rhythm_wav,
        worker_path("skills/chart-guitar-passages/scripts/candidates.py"),
    )
    inputs.update(
        preprocessing="phase-safe-v1",
        tuning=json.dumps(list(open_midi)),
        capo=str(capo_val),
        looper=state.request.looper_mode,
    )
    if not verified_candidates(cand_json, inputs):
        subprocess.run(
            [
                sys.executable,
                str(worker_path("skills/chart-guitar-passages/scripts/candidates.py")),
                "--audio",
                str(target_wav),
                "--rhythm",
                str(rhythm_wav),
                "--origin",
                "0",
                "--output",
                str(cand_json),
            ],
            check=True,
            timeout=1800,
        )
        cand_json.with_suffix(".receipt.json").write_text(
            json.dumps({**inputs, "output": file_digest(cand_json)}), encoding="utf-8"
        )
    cand_data = json.loads(cand_json.read_text(encoding="utf-8"))
    aux_cands = [
        (float(c[0]), float(c[1]), int(c[2]), float(c[3]))
        for c in cand_data.get("notes", [])
    ]
    if aux_cands and forced_tuning_info is None:
        prev_tuning = (tuning_info["tuning_name"], list(open_midi), capo_val)
        tuning_info = detect_tuning_and_capo_from_audio(
            target_audio,
            sr,
            notes=[{"midi": int(c[2])} for c in aux_cands],
        )
        open_midi = list(tuning_info["open_midi"])
        tuning_offsets = list(tuning_info["tuning_offsets"])
        capo_val = int(tuning_info.get("capo", 0))
        if (tuning_info["tuning_name"], open_midi, capo_val) != prev_tuning:
            print(
                f"[Stage -1 Auto-Tuning (candidates)] {tuning_info['tuning_name']} "
                f"({open_midi}, capo={capo_val})"
            )
    bpm = float(cand_data.get("estimated_bpm") or 120.0)
    beat_times = [float(b) for b in cand_data.get("beats", [])]

    progress("transcription")
    resolved_corr = (
        str(corroborator).strip().lower()
        if corroborator is not None
        else ("auto" if use_yourmt3 else "off")
    )
    corr = state.registry.resolve(
        "corroborator",
        "muscriptor" if stage1_backend == "muscriptor_lora" else resolved_corr,
    )
    evidence = corr.corroborate(
        state.stems,
        TranscriptionDraft(
            tuple(NoteEvent(t, d, midi) for t, d, midi, _ in aux_cands),
            metadata={
                "model": "muscriptor_lora"
                if stage1_backend == "muscriptor_lora"
                else muscriptor_model,
                "separator_mode": str(lead_rhythm_report.get("mode_used", "off")),
                "model_checkpoint": state.config.muscriptor_checkpoint,
            },
        ),
        work_dir,
    )
    corr_notes, corroborator_meta = evidence.as_notes(), evidence.metadata
    if evidence.midi is not None:
        corroborator_meta = {**corroborator_meta, "midi_path": str(evidence.midi)}
    is_muscriptor_corr = str(corroborator_meta.get("backend", "")).startswith(
        "muscriptor"
    )
    secondary_corroborator_meta: dict[str, Any] = {
        "backend": "none",
        "midi_path": None,
        "note_count": 0,
    }
    if stage1_backend == "muscriptor_lora" and resolved_corr != "off":
        corroborated_events, secondary_corroborator_meta = (
            extract_secondary_corroborated_events(aux_cands)
        )
    else:
        corroborated_events = (
            None
            if is_muscriptor_corr
            else ([(float(n["t"]), int(n["midi"])) for n in corr_notes] or None)
        )
    corr_midi_path: Path | None = None
    if is_muscriptor_corr and (
        stage1_prob_fusion or stage1_backend == "muscriptor_lora"
    ):
        midi_str = corroborator_meta.get("midi_path")
        cand_midi = (
            Path(str(midi_str))
            if midi_str
            else (work_dir / "missing_corroboration.mid")
        )
        if cand_midi.is_file():
            corr_midi_path = cand_midi
        else:
            raise FileNotFoundError("Selected MuScriptor MIDI is missing")
    if corr_notes:
        print(
            f"[Phase-A Corroboration: {corroborator_meta.get('backend')}] "
            f"{len(corr_notes)} notes ({corroborator_meta.get('elapsed_sec', 0)}s)"
        )

    pitch_model = state.registry.resolve("pitch_transcriber", stage1_backend)
    draft = pitch_model.transcribe(
        state.stems,
        work_dir,
        replace(
            state.config,
            bpm=bpm,
            open_midi=tuple(open_midi),
            capo=capo_val,
            input_midi=corr_midi_path,
            audiofret_checkpoint=audiofret_ckpt,
        ),
    )
    raw_notes = draft.as_notes()
    tart_receipt = draft.metadata

    state.aux_cands = aux_cands
    state.beat_times = beat_times
    state.bpm = bpm
    state.capo_val = capo_val
    state.corr_notes = corr_notes
    state.corroborated_events = corroborated_events
    state.corroborator_meta = corroborator_meta
    state.is_muscriptor_corr = is_muscriptor_corr
    state.open_midi = open_midi
    state.raw_notes = raw_notes
    state.secondary_corroborator_meta = secondary_corroborator_meta
    state.tart_receipt = tart_receipt
    state.tuning_info = tuning_info
    state.tuning_offsets = tuning_offsets
