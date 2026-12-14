"""Chord recognition, player wire compatibility and lossless editing regressions."""

from __future__ import annotations

from copy import deepcopy

import pytest

from src.formatting.chord_shapes import (
    chord_fingers,
    chord_name,
    recognize_chord_shapes,
    with_feedback_chords,
)
from src.models.chord_events import flatten_chord_notes

OPEN = (40, 45, 50, 55, 59, 64)


def _notes(frets: list[int], times: list[float] | None = None) -> list[dict]:
    return [
        dict(
            time=times[s] if times else 1.0,
            sus=0.5,
            string=s,
            fret=f,
            s=s,
            f=f,
            expectedMidi=OPEN[s] + f,
            layer="loop_build_rhythm",
        )
        for s, f in enumerate(frets)
        if f >= 0
    ]


class TestChordNames:
    @pytest.mark.parametrize(
        "pitches,name",
        [
            ([48, 52, 55], "C"),
            ([52, 55, 60], "C/E"),
            ([48, 51, 55], "Cm"),
            ([48, 52, 55, 58], "C7"),
            ([48, 52, 55, 59], "Cmaj7"),
            ([48, 51, 55, 58], "Cm7"),
            ([48, 50, 55], "Csus2"),
            ([48, 53, 55], "Csus4"),
            ([48, 52, 55, 62], "Cadd9"),
            ([48, 51, 54], "Cdim"),
            ([48, 52, 56], "Caug"),
            ([48, 55], "C5"),
            ([52, 60], "C (no5)/E"),
            ([48, 51], "Cm (no5)"),
            ([48, 50], "Csus2 (no5)"),
            ([48, 58], "C7 (shell)"),
            ([41, 52], "Fmaj7 (shell)"),
            ([55, 62, 65], "G7 (no3)"),
            ([48, 53, 55, 58], "C7sus4"),
            ([48, 60], "C octaves"),
            ([48, 49, 54], "C+Db+F#"),
        ],
    )
    def test_exact_pitch_classes_and_inversions(self, pitches, name):
        assert chord_name(pitches) == name

    def test_common_open_and_barre_fingers(self):
        assert chord_fingers([-1, 3, 2, 0, 1, 0]) == [-1, 3, 2, -1, 1, -1]
        assert chord_fingers([-1, 3, 2, 0, 3, 0]) == [-1, 2, 1, -1, 3, -1]
        assert chord_fingers([1, 3, 3, 2, 1, 1]) == [1, 3, 4, 2, 1, 1]
        assert chord_fingers([-1, 8, 6, 8, 9, -1]) == [-1, 2, 1, 3, 4, -1]
        assert chord_fingers([-1, 4, 4, 3, 4, -1]) == [-1, 2, 3, 1, 4, -1]
        assert chord_fingers([1, -1, 10, -1, -1, -1]) == [-1] * 6
        assert chord_fingers([-1, 3, 2, 3, 1, 0]) == [-1, 3, 2, 4, 1, -1]
        assert chord_fingers([-1, 3, 2, 3, 1, -1]) == [-1] * 6


class TestChordEvents:
    def test_wire_round_trip_preserves_all_notes_without_duplicate_targets(self):
        notes = _notes([-1, 3, 2, 0, 1, 0])
        notes[1]["techniques"] = ["palm_mute"]
        notes[1]["pm"] = True
        source = dict(notes=notes, tuning=[0] * 6, capo=0)
        original = deepcopy(source)
        result = with_feedback_chords(source)
        assert source == original
        assert result["notes"] == []
        assert result["templates"][0]["displayName"] == "C"
        assert len(result["chords"]) == 1
        assert result["chords"][0]["hd"] is False
        expanded = flatten_chord_notes(result)
        assert [{k: v for k, v in n.items() if k != "t"} for n in expanded] == notes
        assert with_feedback_chords(result) == result

    def test_strums_keep_individual_attack_times(self):
        notes = _notes([-1, 3, 2, 0, 1, 0], [0, 1, 1.015, 1.030, 1.045, 1.060])
        result = with_feedback_chords(dict(notes=notes))
        assert result["notes"] == notes
        assert result["chords"] == []
        assert result["templates"][0]["name"] == "C"
        assert result["handshapes"][0]["arp"] is True

    def test_melodic_runs_layers_and_nonoverlap_are_not_chords(self):
        notes = _notes([-1, 3, 2, -1, -1, -1])
        notes[1]["time"] = 1.2
        assert recognize_chord_shapes(notes, OPEN) == ([], [])
        notes[1]["time"] = 1.03
        notes[0]["sus"] = 0.01
        assert recognize_chord_shapes(notes, OPEN) == ([], [])
        notes[0]["sus"] = 0.5
        notes[1]["layer"] = "vocal_to_guitar"
        assert recognize_chord_shapes(notes, OPEN) == ([], [])
        notes[1].update(layer="loop_build_rhythm", string=1, s=1)
        assert recognize_chord_shapes(notes, OPEN) == ([], [])

    def test_tuning_and_capo_determine_name(self):
        notes = _notes([-1, 3, 2, 0, 1, 0])
        result = with_feedback_chords(dict(notes=notes, tuning=[-2] * 6, capo=1))
        assert result["templates"][0]["name"] == "B"

    def test_invalid_references_and_template_mismatch_fail(self):
        result = with_feedback_chords(dict(notes=_notes([-1, 3, 2, 0, 1, 0])))
        result["chords"][0]["id"] = 1
        with pytest.raises(ValueError, match="absent template"):
            flatten_chord_notes(result)
        result["chords"][0]["id"] = 0
        result["chords"][0]["notes"][0]["fret"] = 4
        with pytest.raises(ValueError, match="disagree"):
            flatten_chord_notes(result)
