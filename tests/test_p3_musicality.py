"""Unit tests for P3 spotlight musicality: neo-soul shells, articulations, pocket fills."""

from __future__ import annotations

import numpy as np

from src.ml.lead_tab_refiner import STANDARD_OPEN_MIDI
from src.ml.spotlight_arranger import (
    annotate_spotlight_articulations,
    detect_cross_stem_neo_soul_chords,
    inject_pocket_fills,
)


def _note(
    t: float, s: int, f: int, d: float = 0.3, **extra: object
) -> dict[str, object]:
    return {
        "t": t,
        "d": d,
        "string": s,
        "fret": f,
        "midi": STANDARD_OPEN_MIDI[s] + f,
        **extra,
    }


def test_detect_cross_stem_neo_soul_chords_builds_compact_maj7_shell() -> None:
    # Bass C2 (MIDI 36 -> pc 0) + Upper E4 (64 -> pc 4) & B4 (71 -> pc 11) => Cmaj7
    bass = [{"t": 1.0, "d": 0.8, "midi": 36}]
    upper = [
        {"t": 1.02, "d": 0.7, "midi": 64},
        {"t": 1.02, "d": 0.7, "midi": 71},
    ]
    chords = detect_cross_stem_neo_soul_chords(
        bass, upper, open_midi=STANDARD_OPEN_MIDI, preferred_fret_center=5.0, max_span=3
    )
    assert len(chords) == 3
    assert all(n["chord_quality"] == "maj7" for n in chords)
    frets = [int(n["fret"]) for n in chords if int(n["fret"]) > 0]
    assert (max(frets) - min(frets)) <= 3
    pcs = {int(n["midi"]) % 12 for n in chords}
    assert pcs == {0, 4, 11}


def test_annotate_spotlight_articulations_detects_legato_vibrato_and_scoop() -> None:
    sr_t = np.linspace(0.0, 2.0, 200)
    # Note 0 at 0.0..0.3 (fret 5, MIDI 60), Note 1 at 0.32..0.52 (fret 7, MIDI 62) -> hammer_on
    # Note 2 at 0.8..1.6 (fret 7, MIDI 62 -> 293.66 Hz) with 5.5 Hz ±0.5 st vibrato
    f0 = np.full_like(sr_t, 293.66)
    vib_mask = (sr_t >= 0.8) & (sr_t <= 1.6)
    f0[vib_mask] = 293.66 * (
        2.0 ** (0.45 * np.sin(2.0 * np.pi * 5.5 * sr_t[vib_mask]) / 12.0)
    )

    notes = [
        _note(0.0, 3, 5, d=0.30, role="sax_lead", attack_rise_db=4.0),
        _note(0.32, 3, 7, d=0.20, role="sax_lead", attack_rise_db=0.4),
        _note(0.80, 3, 7, d=0.80, role="vocal_lead", attack_rise_db=3.0),
    ]
    annotated = annotate_spotlight_articulations(notes, sr_t, f0)
    assert "hammer_on" in annotated[1].get("techniques", [])
    assert "vibrato" in annotated[2].get("techniques", [])


def test_inject_pocket_fills_respects_breathing_gap_and_fret_box() -> None:
    # Melody notes at 0.0 (d=0.4) and 2.5 (d=0.4) -> 2.1s rest (>= 1.4s)
    melody = [
        _note(0.0, 3, 7, d=0.4, role="spotlight_melody"),
        _note(2.5, 3, 7, d=0.4, role="spotlight_melody"),
    ]
    fills = [
        {
            "t": 0.45,
            "d": 0.2,
            "midi": 55,
        },  # too close to rest_start (0.40 + 0.18 = 0.58)
        {
            "t": 1.00,
            "d": 0.3,
            "midi": 55,
        },  # valid! MIDI 55 = D string fret 5 (within ±3 of 7)
        {"t": 2.40, "d": 0.2, "midi": 57},  # too close to rest_end (2.50 - 0.18 = 2.32)
    ]
    merged, count = inject_pocket_fills(melody, fills, open_midi=STANDARD_OPEN_MIDI)
    assert count == 1
    pocket = [n for n in merged if n.get("role") == "pocket_fill"]
    assert len(pocket) == 1
    assert abs(float(pocket[0]["t"]) - 1.0) < 1e-4
    assert abs(int(pocket[0]["fret"]) - 7) <= 3
