"""Unified Phase-A Specialist Audio ML & DSP Guitar Transcription Service."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from src.audio.lead_rhythm_separator import separate_lead_rhythm_guitar_stem
from src.audio.multimodal_stem_fusion import (
    cancel_exact_hardware_loop,
    fuse_misrouted_guitar_stem_files,
    separate_guitar_stem_with_roformer_if_available,
)
from src.ml.lead_tab_refiner import (
    attach_audiofret_priors,
    detect_tuning_and_capo_from_audio,
    refine_lead_tab,
)
from src.ml.muscriptor_transcriber import (
    DEFAULT_MUSCRIPTOR_SELECTION,
    transcribe_guitar_corroboration,
)

from src.config import resolve_models_dir

DEFAULT_STAGE1_CHECKPOINTS: tuple[Path, ...] = (
    resolve_models_dir() / "tart-finetuned" / "stage1" / "best_stage1_wise.pth",
    resolve_models_dir() / "tart-finetuned" / "stage1" / "best_stage1.pth",
)


def has_finetuned_tart_stage1() -> bool:
    """Return True if a fine-tuned TART Stage-1 checkpoint exists on disk."""
    return any(p.is_file() for p in DEFAULT_STAGE1_CHECKPOINTS)


def load_tart_jams_notes(jams_path: str | Path) -> list[dict[str, Any]]:
    """Parse TART output JAMS tab_note annotations into 0-indexed string/fret/midi dicts."""
    data = json.loads(Path(jams_path).read_text(encoding="utf-8"))
    ann = next(a for a in data["annotations"] if a["namespace"] == "tab_note")
    notes: list[dict[str, Any]] = []
    for obs in ann["data"]:
        v = obs["value"]
        note = {
            "t": round(float(obs["time"]), 4),
            "d": round(float(obs["duration"]), 4),
            "string": 6 - int(v["string"]),
            "fret": int(v["fret"]),
            "midi": int(v["pitch"]),
        }
        if v.get("velocity") is not None:
            note["velocity"] = max(1, min(127, int(v["velocity"])))
        notes.append(note)
    notes.sort(key=lambda n: (n["t"], n["midi"]))
    return notes


def run_phase_a_guitar_refinement(
    mix_wav: Path,
    work_dir: Path,
    *,
    raw_tart_notes: list[dict[str, Any]],
    audiofret_priors: list[dict[str, Any]] | None = None,
    auxiliary_candidates: list[Any] | None = None,
    use_roformer: bool = True,
    lead_rhythm_sep: str = "auto",
    looper_mode: str = "auto",
    use_yourmt3: bool = True,
    corroborator: str | None = None,
    muscriptor_model: str = DEFAULT_MUSCRIPTOR_SELECTION,
    extract_lead_only: bool = False,
) -> dict[str, Any]:
    """Run the unified Phase-A stem separation, tuning/capo detection, and DSP tab refinement."""
    work_dir.mkdir(parents=True, exist_ok=True)
    target_wav = mix_wav
    sep_stems_map: dict[str, str] | None = None
    separator_used = "none"
    lead_rhythm_report: dict[str, Any] = {"mode_used": "off"}
    loop_report: dict[str, Any] = {"loop_detected": False}
    lead_sep_audio: np.ndarray | None = None
    rhythm_sep_audio: np.ndarray | None = None

    if use_roformer:
        roformer_wav, roformer_meta = separate_guitar_stem_with_roformer_if_available(
            mix_wav, work_dir / "roformer_stems"
        )
        if roformer_wav is not None and roformer_wav.is_file():
            stems_map = roformer_meta.get("stems_map")
            if isinstance(stems_map, dict) and "guitar" in stems_map:
                sep_stems_map = {str(k): str(v) for k, v in stems_map.items()}
                fused_wav = work_dir / "roformer_guitar_fused.wav"
                chosen_str, _audit = fuse_misrouted_guitar_stem_files(
                    sep_stems_map, str(fused_wav), has_sung_lyrics=True
                )
                target_wav = Path(chosen_str)
            else:
                target_wav = roformer_wav
            separator_used = "bs_roformer"

    if lead_rhythm_sep in ("auto", "on"):
        target_wav, lr_rep = separate_lead_rhythm_guitar_stem(
            target_wav,
            work_dir / "lead_rhythm_sep",
            stems_map=sep_stems_map,
            mode=lead_rhythm_sep,
        )
        lead_rhythm_report = lr_rep.to_dict()
        if lr_rep.rhythm_wav and Path(lr_rep.rhythm_wav).is_file():
            lead_sep_audio, _ = sf.read(str(target_wav), dtype="float32")
            rhythm_sep_audio, _ = sf.read(str(lr_rep.rhythm_wav), dtype="float32")

    target_audio, sr = sf.read(str(target_wav), dtype="float32", always_2d=True)
    if looper_mode in ("auto", "on"):
        lead_cancelled, _loop_rec, loop_report = cancel_exact_hardware_loop(
            target_audio, sample_rate=int(sr)
        )
        if loop_report.get("loop_detected"):
            target_audio = lead_cancelled

    notes = [dict(n) for n in raw_tart_notes]
    if audiofret_priors:
        notes = attach_audiofret_priors(notes, audiofret_priors)

    tuning_info = detect_tuning_and_capo_from_audio(target_audio, int(sr), notes=notes)
    open_midi = list(tuning_info["open_midi"])
    capo_val = int(tuning_info.get("capo", 0))
    eff_open_midi = [int(p) + capo_val for p in open_midi]

    resolved_corr = (
        str(corroborator).strip().lower()
        if corroborator is not None
        else ("auto" if use_yourmt3 else "off")
    )
    corr_notes, corr_meta = transcribe_guitar_corroboration(
        target_wav,
        corroborator=resolved_corr,
        muscriptor_model=muscriptor_model,
        separator_mode=str(lead_rhythm_report.get("mode_used", "off")),
        origin_sec=0.0,
        cache_dir=work_dir,
    )
    is_muscriptor_corr = str(corr_meta.get("backend", "")).startswith("muscriptor")
    corroborated_events = (
        None
        if is_muscriptor_corr
        else ([(float(n["t"]), int(n["midi"])) for n in corr_notes] or None)
    )

    refined_notes, ref_report = refine_lead_tab(
        notes,
        target_audio,
        int(sr),
        lead_audio=lead_sep_audio,
        rhythm_audio=rhythm_sep_audio,
        open_midi=eff_open_midi,
        extract_lead_only=extract_lead_only,
        auxiliary_candidates=auxiliary_candidates,
        use_spectrogram_gate=True,
        detect_techniques=True,
        corroborated_events=corroborated_events,
        muscriptor_notes=corr_notes if is_muscriptor_corr else None,
        onset_shift_sec=0.0 if has_finetuned_tart_stage1() else -0.010,
    )
    return {
        "notes": refined_notes,
        "refiner_report": ref_report,
        "tuning_info": tuning_info,
        "effective_open_midi": eff_open_midi,
        "separator_used": separator_used,
        "stems_map": sep_stems_map,
        "lead_rhythm_report": lead_rhythm_report,
        "loop_report": loop_report,
        "corroborator": corr_meta,
        "target_wav": str(target_wav),
    }
