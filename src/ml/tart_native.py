"""Unified native in-repo Stage-1 + AudioFret transcription runner."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
from typing import Any
from xml.etree import ElementTree as ET

from src.ml.tart_audiofret import (
    STANDARD_TUNING,
    TabEvent,
    run_audiofret_native,
)
from src.ml.tart_stage1 import transcribe_stage1_native


def parse_tuning_high_to_low(open_midi: str | None) -> tuple[int, ...]:
    """Convert low-to-high or high-to-low tuning string into AudioFret's high-to-low tuple."""
    if not open_midi:
        return STANDARD_TUNING
    vals = [
        int(tok.strip())
        for tok in str(open_midi).replace(",", " ").split()
        if tok.strip()
    ]
    if len(vals) != 6:
        return STANDARD_TUNING
    return tuple(reversed(vals)) if vals[0] < vals[-1] else tuple(vals)


def _write_jams(
    tab_events: list[TabEvent],
    output_path: Path,
    *,
    tuning: tuple[int, ...],
    capo: int,
    tempo: int,
) -> None:
    duration = max(
        (ev.onset_sec + ev.duration_sec for ev in tab_events),
        default=1.0,
    )
    jams_dict = {
        "annotations": [
            {
                "namespace": "tab_note",
                "data": [
                    {
                        "time": float(ev.onset_sec),
                        "duration": float(ev.duration_sec),
                        "value": {
                            "string": int(ev.string),
                            "fret": int(ev.fret),
                            "pitch": int(ev.pitch),
                            "technique": None,
                        },
                        "confidence": 1.0,
                    }
                    for ev in tab_events
                ],
                "annotation_metadata": {
                    "curator": {},
                    "annotator": {"name": "native-tart-audiofret"},
                    "version": "1.0",
                    "corpus": "",
                    "annotation_tools": "feedback-chart-generation",
                    "annotation_rules": "",
                    "validation": "",
                    "data_source": "program",
                },
                "sandbox": {},
            }
        ],
        "file_metadata": {
            "duration": float(duration),
            "identifiers": {},
            "jams_version": "0.3.4",
        },
        "sandbox": {
            "tuning": list(tuning),
            "capo": int(capo),
            "tempo": int(tempo),
        },
    }
    output_path.write_text(json.dumps(jams_dict, indent=2), encoding="utf-8")


def _write_minimal_musicxml(
    tab_events: list[TabEvent],
    output_path: Path,
    *,
    tempo: int,
) -> None:
    root = ET.Element("score-partwise", version="3.1")
    part_list = ET.SubElement(root, "part-list")
    score_part = ET.SubElement(part_list, "score-part", id="P1")
    ET.SubElement(score_part, "part-name").text = "Guitar"
    part = ET.SubElement(root, "part", id="P1")
    measure = ET.SubElement(part, "measure", number="1")
    attrs = ET.SubElement(measure, "attributes")
    ET.SubElement(attrs, "divisions").text = "4"
    direction = ET.SubElement(measure, "direction")
    ET.SubElement(direction, "sound", tempo=str(int(tempo)))
    for ev in tab_events[:256]:
        note_el = ET.SubElement(measure, "note")
        notations = ET.SubElement(note_el, "notations")
        tech = ET.SubElement(notations, "technical")
        ET.SubElement(tech, "string").text = str(int(ev.string))
        ET.SubElement(tech, "fret").text = str(int(ev.fret))
    ET.ElementTree(root).write(output_path, encoding="utf-8", xml_declaration=True)


def run_tart_native(
    phase_safe_wav: Path,
    output_dir: Path,
    *,
    tempo: int = 120,
    open_midi: str | None = None,
    capo: int = 0,
    stage1_ckpt: Path | None = None,
    stage1_arch: str = "auto",
    audiofret_ckpt: Path | None = None,
    onset_threshold: float | None = None,
    frame_threshold: float | None = None,
    offset_threshold: float | None = None,
    corroboration_midi: Path | None = None,
    input_midi: Path | None = None,
    analysis_min_dur_sec: float = 0.0,
    max_notes_per_chunk: int = 100,
    device: str | None = None,
) -> dict[str, Any]:
    """Run Stage-1 + AudioFret natively in-process without ``scratch/tart-trial``."""
    output_dir.mkdir(parents=True, exist_ok=True)
    midi_out = output_dir / "tart.mid"
    jams_out = output_dir / "tart.jams"
    priors_out = output_dir / "tart.audiofret_priors.json"
    xml_out = output_dir / "tart.musicxml"
    tech_out = output_dir / "techniques.json"

    if input_midi is not None and input_midi.is_file():
        shutil.copy2(input_midi, midi_out)
    else:
        if stage1_ckpt is None or not stage1_ckpt.is_file():
            raise FileNotFoundError(
                f"Stage-1 checkpoint not found: {stage1_ckpt}. "
                "Run `feedback-chart-generation setup-models` or pass --stage1-ckpt."
            )
        transcribe_stage1_native(
            phase_safe_wav,
            stage1_ckpt,
            midi_out,
            stage1_arch=stage1_arch,
            onset_threshold=0.21 if onset_threshold is None else float(onset_threshold),
            frame_threshold=0.14 if frame_threshold is None else float(frame_threshold),
            offset_threshold=0.30
            if offset_threshold is None
            else float(offset_threshold),
            corroboration_midi=corroboration_midi,
            device=device,
        )

    if audiofret_ckpt is None or not audiofret_ckpt.is_file():
        raise FileNotFoundError(
            f"AudioFret checkpoint not found: {audiofret_ckpt}. "
            "Run `feedback-chart-generation setup-models` or pass --audiofret-ckpt."
        )

    tuning_hl = parse_tuning_high_to_low(open_midi)
    tab_events = run_audiofret_native(
        midi_out,
        phase_safe_wav,
        audiofret_ckpt,
        tuning=tuning_hl,
        capo=capo,
        priors_out_path=priors_out,
        max_notes_per_chunk=max_notes_per_chunk,
        analysis_min_dur_sec=analysis_min_dur_sec,
        device=device,
    )

    _write_jams(tab_events, jams_out, tuning=tuning_hl, capo=capo, tempo=tempo)
    _write_minimal_musicxml(tab_events, xml_out, tempo=tempo)
    tech_out.write_text("[]", encoding="utf-8")

    return {
        "backend": "native",
        "note_count": len(tab_events),
        "midi": str(midi_out),
        "jams": str(jams_out),
        "priors": str(priors_out),
        "musicxml": str(xml_out),
    }
