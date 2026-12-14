"""Exact pitch, sustain collision and protected melody/technique regressions."""

from __future__ import annotations

from copy import deepcopy

import pytest

from src.ml.chord_playability import (
    audit_sounding_grips,
    compact_guitar_notes,
    compact_voicings,
    revoice_loop_grips,
    revoice_natural_guitar_chords,
)
from src.models.chord_events import flatten_chord_notes

OPEN = (40, 45, 50, 55, 59, 64)


def note(s: int, f: int, t: float = 1.0, d: float = 0.5) -> dict:
    """Build a playable wire note with an explicit pitch identity."""
    return dict(
        string=s,
        fret=f,
        time=t,
        sus=d,
        expectedMidi=OPEN[s] + f,
        layer="loop_build_rhythm",
    )


class TestCompactVoicings:
    def test_preserves_unisons_as_distinct_strings(self):
        choices = compact_voicings((64, 64), OPEN)
        assert choices
        assert all(len({s for s, _ in c}) == 2 for c in choices)
        assert all(tuple(OPEN[s] + f for s, f in c) == (64, 64) for c in choices)

    def test_impossible_chords_remain_impossible(self):
        assert compact_voicings((41, 75), OPEN) == []
        assert compact_voicings((39,), OPEN) == []
        assert compact_voicings((64,) * 7, OPEN) == []

    def test_alternate_tuning_and_capo_use_effective_pitches(self):
        opened = tuple(p - 1 for p in OPEN)
        assert ((0, 1), (4, 1)) in compact_voicings((40, 59), opened)


class TestGripReview:
    def test_compacts_wide_chord_preserving_metadata_and_difficulty(self):
        notes = [note(0, 1), note(2, 10)]
        source = dict(notes=notes, levels=[dict(notes=deepcopy(notes))])
        frozen = deepcopy(source)
        result, report = revoice_loop_grips(source)
        assert source == frozen
        assert len(report["edits"]) == 1
        expanded = flatten_chord_notes(result)
        assert [(n["string"], n["fret"]) for n in expanded] == [(0, 1), (4, 1)]
        assert [n["expectedMidi"] for n in expanded] == [41, 60]
        assert result["levels"][0]["notes"][1]["fret"] == 1
        assert report["after"]["flagged_attacks"] == 0
        assert result["qa_audit"]["completed"] is False

    @pytest.mark.parametrize("other", [note(4, 0, 0.8, 0.4), note(4, 0, 1.2, 0.4)])
    def test_rejects_carried_or_following_sustain_collisions(self, other):
        source = dict(notes=[other, note(0, 1), note(2, 10)])
        result, report = revoice_loop_grips(source)
        assert not report["edits"]
        assert result == source
        assert report["decisions"][0]["status"] == "overlap_review_needed"

    def test_ringing_low_note_is_included_in_high_note_audit(self):
        source = dict(notes=[note(0, 1, 0, 2), note(5, 11, 1, 0.5)])
        report = audit_sounding_grips(source)
        assert report["issues"][0]["pitches"] == [41, 75]
        assert report["issues"][0]["status"] == "arrangement_review_needed"

    def test_compacts_a_grip_across_attacks_without_shortening_a_carried_note(self):
        original = [
            note(4, 8, 1.0, 0.8),
            note(5, 0, 1.0, 0.15),
            note(0, 3, 1.3, 0.2),
            note(2, 10, 1.3, 0.2),
        ]
        result, report = revoice_loop_grips({"notes": original}, scope="guitar")
        assert report["before"]["flagged_attacks"] == 1
        assert report["after"]["flagged_attacks"] == 0
        assert report["decisions"][0]["status"] == "revoiced_across_attacks"
        before = sorted((n["time"], n["sus"], n["expectedMidi"]) for n in original)
        after = sorted(
            (n["time"], n["sus"], n["expectedMidi"])
            for n in flatten_chord_notes(result)
        )
        assert before == after

        pinned = [original[0], original[1] | {"techniques": ["vibrato"]}, *original[2:]]
        blocked, report = revoice_loop_grips({"notes": pinned}, scope="guitar")
        assert blocked == {"notes": pinned}
        assert report["after"]["flagged_attacks"] == 1

    @pytest.mark.parametrize(
        "extra",
        [dict(layer="vocal_to_guitar"), dict(techniques=["slide"]), dict(sl=True)],
    )
    def test_protects_vocals_and_techniques(self, extra):
        source = dict(notes=[note(0, 1) | extra, note(2, 10) | extra])
        assert revoice_loop_grips(source)[0] == source

    def test_rejects_inconsistent_pitch_metadata(self):
        source = dict(notes=[note(0, 1), note(2, 10) | dict(expectedMidi=61)])
        with pytest.raises(ValueError, match="pitch disagrees"):
            revoice_loop_grips(source)

    def test_preserves_strums_and_existing_compact_shapes(self):
        source = dict(notes=[note(0, 1), note(2, 10, 1.03)])
        assert revoice_loop_grips(source)[0] == source
        source = dict(notes=[note(0, 1), note(4, 1)])
        assert revoice_loop_grips(source)[0] == source

    def test_guitar_scope_compacts_staggered_grip_around_pinned_mutes(self):
        notes = [
            note(0, 6) | {"pm": True},
            note(1, 8) | {"techniques": ["palm_mute"]},
            note(2, 10, 1.0235),
        ]
        source = dict(notes=notes, levels=[dict(notes=deepcopy(notes))])
        result, report = revoice_loop_grips(source, scope="guitar")
        expanded = flatten_chord_notes(result)
        assert [(n["string"], n["fret"], n["time"], n["sus"]) for n in expanded] == [
            (0, 6, 1.0, 0.5),
            (1, 8, 1.0, 0.5),
            (3, 5, 1.0235, 0.5),
        ]
        assert expanded[0]["pm"] and expanded[1]["techniques"] == ["palm_mute"]
        assert result["levels"][0]["notes"][2]["fret"] == 5
        assert report["after"]["flagged_attacks"] == 0

    def test_guitar_scope_pins_slide_landing(self):
        source = dict(notes=[note(0, 1), note(2, 10) | {"sl": 12}, note(2, 12, 1.6)])
        result, report = revoice_loop_grips(source, scope="guitar")
        assert result == source
        assert report["decisions"][0]["status"] == "protected_technique"

    def test_generator_notes_keep_native_sustains_and_guitar_pitch(self):
        notes = [
            dict(t=1.0, dur=0.11, s=0, f=6, midi=46, techniques=["palm_mute"]),
            dict(t=1.0, dur=0.09, s=1, f=8, midi=53, techniques=["palm_mute"]),
            dict(t=1.0235, dur=0.07, s=2, f=10, midi=60),
        ]
        edited, report = compact_guitar_notes(notes, OPEN)
        assert report["edits"] == [dict(time=1.0235, before=[2, 10], after=[3, 5])]
        assert [(n["t"], n["dur"], OPEN[n["s"]] + n["f"]) for n in edited] == [
            (n["t"], n["dur"], n["midi"]) for n in notes
        ]


class TestNaturalGuitarChords:
    def test_revoices_crossed_high_open_triad_to_standard_bm_shape(self):
        notes = [note(2, 12), note(3, 11), note(4, 0)]
        source = dict(notes=notes, levels=[dict(level=5, notes=deepcopy(notes))])
        result, report = revoice_natural_guitar_chords(source)
        expanded = flatten_chord_notes(result)
        assert [(n["string"], n["fret"]) for n in expanded] == [(3, 4), (4, 3), (5, 2)]
        assert [n["expectedMidi"] for n in expanded] == [59, 62, 66]
        assert result["templates"][0]["name"] == "Bm"
        assert report["idiomatic_revoiced"] == 1

    def test_simplifies_octave_doubled_cadd9_cluster_to_open_cadd9(self):
        notes = [note(0, 8), note(1, 7), note(2, 5), note(3, 5), note(4, 3)]
        source = dict(
            notes=notes,
            levels=[
                dict(level=1, notes=[deepcopy(notes[0])]),
                dict(level=5, notes=deepcopy(notes)),
            ],
        )
        result, report = revoice_natural_guitar_chords(source)
        expanded = flatten_chord_notes(result)
        assert [(n["string"], n["fret"]) for n in expanded] == [
            (1, 3),
            (2, 2),
            (3, 0),
            (4, 3),
        ]
        assert result["templates"][0]["name"] == "Cadd9"
        assert len(report["simplified_clusters"]) == 1
        assert report["simplified_clusters"][0]["mode"] == "drop_octave_doubling"
        assert result["levels"][0]["note_count"] == 1
        assert result["levels"][1]["note_count"] == 4

    def test_simplifies_close_voiced_seventh_cluster_to_standard_barre_grip(self):
        notes = [note(1, 13), note(2, 3), note(3, 1), note(4, 2)]
        source = dict(notes=notes, levels=[dict(level=5, notes=deepcopy(notes))])
        result, report = revoice_natural_guitar_chords(source)
        assert report["after"]["flagged_attacks"] == 0
        assert len(report["simplified_clusters"]) == 1
        assert result["templates"][0]["name"].startswith("Bbm7")

    def test_preserves_pure_open_dyads_under_high_melody_context(self):
        notes = [
            note(4, 9, 0.2, 0.2),
            note(2, 0, 1.0, 0.4),
            note(3, 0, 1.0, 0.4),
            note(4, 9, 1.8, 0.2),
        ]
        result, report = revoice_natural_guitar_chords({"notes": notes})
        expanded = flatten_chord_notes(result)
        chord_sf = [(n["string"], n["fret"]) for n in expanded if n["time"] == 1.0]
        assert chord_sf == [(2, 0), (3, 0)]
        assert report["edits"] == []

    def test_simplifies_open_a_plus_d6_amaj7_cluster_to_open_position(self):
        notes = [note(1, 0), note(2, 6), note(3, 2), note(4, 2)]
        result, report = revoice_natural_guitar_chords({"notes": notes})
        expanded = flatten_chord_notes(result)
        assert [(n["string"], n["fret"]) for n in expanded] == [(1, 0), (3, 1), (4, 2)]
        assert len(report["simplified_clusters"]) == 1

    def test_preserves_clean_tenth_fret_a_shape_barre_in_high_neck_context(self):
        chord_a = [
            note(1, 10, 1.0, 0.3),
            note(2, 12, 1.0, 0.3),
            note(3, 12, 1.0, 0.3),
            note(4, 12, 1.0, 0.3),
        ]
        chord_b = [
            note(1, 8, 1.5, 0.3),
            note(2, 10, 1.5, 0.3),
            note(3, 10, 1.5, 0.3),
            note(4, 10, 1.5, 0.3),
        ]
        result, report = revoice_natural_guitar_chords({"notes": chord_a + chord_b})
        assert report["edits"] == []
        expanded = flatten_chord_notes(result)
        assert [(n["string"], n["fret"]) for n in expanded[:4]] == [
            (1, 10),
            (2, 12),
            (3, 12),
            (4, 12),
        ]

    def test_separates_exact_pitch_revoicing_from_cluster_simplification(self):
        # Crossed Bm triad (exact-pitch revoiceable) + octave-doubled Cadd9 (impossible exact-pitch)
        crossed_bm = [
            note(2, 12, 1.0, 0.4),
            note(3, 11, 1.0, 0.4),
            note(4, 0, 1.0, 0.4),
        ]
        cadd9_cluster = [
            note(0, 8, 2.0, 0.4),
            note(1, 7, 2.0, 0.4),
            note(2, 5, 2.0, 0.4),
            note(3, 5, 2.0, 0.4),
            note(4, 3, 2.0, 0.4),
        ]
        source = {"notes": crossed_bm + cadd9_cluster}
        exact_only, rep_exact = revoice_natural_guitar_chords(
            source, allow_cluster_simplification=False
        )
        assert rep_exact["idiomatic_revoiced"] == 1
        assert rep_exact["simplified_clusters"] == []
        assert len(rep_exact["pending_cluster_reviews"]) == 1
        assert rep_exact["pending_cluster_reviews"][0]["mode"] == "drop_octave_doubling"
        # Every single sounding pitch must be 100% preserved when simplification is disabled
        orig_pitches = sorted(
            (n["time"], n["expectedMidi"]) for n in crossed_bm + cadd9_cluster
        )
        after_pitches = sorted(
            (n["time"], n["expectedMidi"]) for n in flatten_chord_notes(exact_only)
        )
        assert after_pitches == orig_pitches

    def test_preserve_existing_arrangement_beats_keeps_customized_grid(self):
        from src.ml.chord_playability import preserve_existing_arrangement_beats

        updated = {"notes": [note(0, 0)], "beats": [{"time": 0.0, "measure": 1}]}
        live = {
            "notes": [note(0, 0)],
            "beats": [{"time": 0.125, "measure": 1}, {"time": 0.625, "measure": -1}],
        }
        merged = preserve_existing_arrangement_beats(updated, live)
        assert merged["beats"] == live["beats"]

    def test_studio_naturalize_chords_defaults_to_exact_pitch_and_allows_opt_in_simplify(
        self,
    ):
        from src.studio.chart_studio import StudioEditRequest, apply_studio_edit

        cadd9 = [
            {
                "id": f"n-{i}",
                "t": 1.0,
                "d": 0.4,
                "string": s,
                "fret": f,
                "midi": OPEN[s] + f,
            }
            for i, (s, f) in enumerate(((0, 8), (1, 7), (2, 5), (3, 5), (4, 3)))
        ]
        res_exact = apply_studio_edit(
            StudioEditRequest(action="naturalize_chords", notes=cadd9)
        )
        assert res_exact["summary"]["simplified_clusters"] == 0
        assert res_exact["summary"]["pending_cluster_reviews"] == 1
        assert len(res_exact["notes"]) == 5

        res_simp = apply_studio_edit(
            StudioEditRequest(
                action="naturalize_chords",
                notes=cadd9,
                allow_cluster_simplification=True,
            )
        )
        assert res_simp["summary"]["simplified_clusters"] == 1
        assert len(res_simp["notes"]) == 4
