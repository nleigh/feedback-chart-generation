"""Export a frozen passage candidate from the playable tab in TART JAMS."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any


def extract(
    jams: Path,
    start: float,
    end: float,
    origin: float,
    open_midi: list[int],
    refine: bool = False,
    audio_path: Path | None = None,
    lead_stem: Path | None = None,
    rhythm_stem: Path | None = None,
    candidates_path: Path | None = None,
    separate_loop: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Map TART strings to low-to-high order and audit its two pitch representations."""
    if (
        not all(math.isfinite(x) for x in (start, end, origin))
        or not 0 <= origin <= start < end
    ):
        raise ValueError("Expected finite song times with 0 <= origin <= start < end")
    if len(open_midi) != 6 or any(
        isinstance(p, bool) or not isinstance(p, int) or not 0 <= p <= 127
        for p in open_midi
    ):
        raise ValueError(
            "Supply six effective open MIDI pitches in low-to-high string order"
        )
    content = jams.read_bytes()
    annotations = [
        a for a in json.loads(content)["annotations"] if a["namespace"] == "tab_note"
    ]
    if len(annotations) != 1:
        raise ValueError("Expected exactly one TART tab_note annotation")
    notes, differences = [], []
    raw_with_pitch = []
    for observation in annotations[0]["data"]:
        attack = origin + float(observation["time"])
        duration = float(observation["duration"])
        if not math.isfinite(attack) or not math.isfinite(duration) or duration < 0:
            raise ValueError("Invalid note timing")
        if not start <= attack < end:
            continue
        value = observation["value"]
        string, fret, pitch = (value[k] for k in ("string", "fret", "pitch"))
        if any(
            isinstance(i, bool) or not isinstance(i, int) for i in (string, fret, pitch)
        ) or not (1 <= string <= 6 and 0 <= fret <= 24 and 0 <= pitch <= 127):
            raise ValueError(f"Unrepresentable tab event at {attack} s: {value}")
        string = 6 - string
        note = dict(t=round(attack, 7), d=round(duration, 7), string=string, fret=fret)
        notes.append(note)
        raw_with_pitch.append(dict(**note, midi=pitch))
        sounding = open_midi[string] + fret
        if sounding != pitch:
            differences.append(dict(**note, detected=pitch, sounding=sounding))

    refinement_report: dict[str, Any] | None = None
    if refine:
        import numpy as np
        import soundfile as sf

        from src.ml.lead_tab_refiner import (
            refine_lead_tab,
            separate_repeating_loop_and_lead,
        )

        if audio_path is not None and audio_path.is_file():
            g_audio, sr = sf.read(str(audio_path), dtype="float32")
        else:
            g_audio, sr = np.zeros(0, dtype=np.float32), 22050
        l_audio = (
            sf.read(str(lead_stem), dtype="float32")[0]
            if lead_stem is not None and lead_stem.is_file()
            else None
        )
        r_audio = (
            sf.read(str(rhythm_stem), dtype="float32")[0]
            if rhythm_stem is not None and rhythm_stem.is_file()
            else None
        )
        local_notes = [
            dict(n, t=round(float(n["t"]) - origin, 7)) for n in raw_with_pitch
        ]
        aux_candidates: list[Any] | None = None
        if candidates_path is not None and candidates_path.is_file():
            cand_data = json.loads(candidates_path.read_text(encoding="utf-8"))
            raw_cands = (
                cand_data.get("notes", []) if isinstance(cand_data, dict) else cand_data
            )
            aux_candidates = [
                (
                    float(c[0]) - origin,
                    float(c[1]) - origin,
                    int(c[2]),
                    float(c[3]) if len(c) >= 4 else 0.7,
                )
                for c in raw_cands
                if isinstance(c, (list, tuple))
                and len(c) >= 3
                and start <= float(c[0]) < end
            ]
        refined_local, refinement_report = refine_lead_tab(
            local_notes,
            g_audio,
            int(sr),
            lead_audio=l_audio,
            rhythm_audio=r_audio,
            open_midi=open_midi,
            extract_lead_only=lead_stem is not None,
            auxiliary_candidates=aux_candidates,
        )
        notes = [
            dict(
                t=round(float(n["t"]) + origin, 7),
                d=round(float(n["d"]), 7),
                string=int(n["string"]),
                fret=int(n["fret"]),
            )
            for n in refined_local
        ]
        if separate_loop and refinement_report is not None:
            loop_local, lead_local, loop_stats = separate_repeating_loop_and_lead(
                refined_local, open_midi=open_midi
            )
            refinement_report["loop_separation"] = loop_stats
            refinement_report["loop_accompaniment"] = [
                dict(
                    t=round(float(n["t"]) + origin, 7),
                    d=round(float(n["d"]), 7),
                    string=int(n["string"]),
                    fret=int(n["fret"]),
                )
                for n in loop_local
            ]
            refinement_report["lead_foreground"] = [
                dict(
                    t=round(float(n["t"]) + origin, 7),
                    d=round(float(n["d"]), 7),
                    string=int(n["string"]),
                    fret=int(n["fret"]),
                )
                for n in lead_local
            ]
    overlaps = []
    for string in range(6):
        group = sorted(
            (n for n in notes if n["string"] == string), key=lambda n: n["t"]
        )
        for a, b in zip(group, group[1:]):
            excess = a["t"] + a["d"] - b["t"]
            if excess > 0.015:
                overlaps.append(
                    dict(
                        string=string,
                        first=a["t"],
                        next=b["t"],
                        seconds=round(excess, 7),
                    )
                )
    audit: dict[str, Any] = dict(
        jams_sha256=hashlib.sha256(content).hexdigest(),
        origin=origin,
        start=start,
        end=end,
        open_midi=open_midi,
        notes=len(notes),
        pitch_disagreements=differences,
        adjacent_same_string_overlaps_over_15ms=overlaps,
    )
    if refinement_report is not None:
        audit["refinement_report"] = refinement_report
    return notes, audit


def main() -> None:
    """Write the timed notes and diagnostics into a new passage folder."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jams", type=Path)
    for name in ("origin", "start", "end"):
        parser.add_argument("--" + name, type=float, required=True)
    parser.add_argument(
        "--open-midi", type=int, nargs=6, default=[40, 45, 50, 55, 59, 64]
    )
    parser.add_argument("--refine", action="store_true")
    parser.add_argument("--separate-loop", action="store_true")
    parser.add_argument("--audio", type=Path)
    parser.add_argument("--lead-stem", type=Path)
    parser.add_argument("--rhythm-stem", type=Path)
    parser.add_argument("--candidates", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    notes, audit = extract(
        args.jams,
        args.start,
        args.end,
        args.origin,
        args.open_midi,
        refine=args.refine,
        audio_path=args.audio,
        lead_stem=args.lead_stem,
        rhythm_stem=args.rhythm_stem,
        candidates_path=args.candidates,
        separate_loop=args.separate_loop,
    )
    args.output.mkdir(parents=True, exist_ok=False)
    for name, value in (("notes", notes), ("audit", audit)):
        (args.output / (name + ".json")).write_text(
            json.dumps(value, indent=2) + "\n", encoding="utf-8"
        )
    if args.separate_loop and "refinement_report" in audit:
        rep = audit["refinement_report"]
        for out_name, key in (
            ("loop_notes", "loop_accompaniment"),
            ("lead_notes", "lead_foreground"),
        ):
            if key in rep:
                (args.output / (out_name + ".json")).write_text(
                    json.dumps(rep[key], indent=2) + "\n", encoding="utf-8"
                )
    print(
        f"{len(notes)} tab events, {len(audit['pitch_disagreements'])} pitch disagreements"
    )


if __name__ == "__main__":
    main()
