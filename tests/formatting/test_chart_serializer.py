from __future__ import annotations

import json

import pytest

from src.formatting.chart_serializer import serialize_arrangement, STANDARD_E_TUNING


@pytest.fixture
def sample_notes():
    """Return sample notes list for serializer tests."""
    return [
        {"time": 0.0, "sus": 0.5, "string": 0, "fret": 5},
        {"time": 0.5, "sus": 0.25, "string": 1, "fret": 3},
        {"time": 1.0, "sus": 1.0, "string": 5, "fret": 7},
    ]


class TestSerializeArrangement:
    """Tests for serialize_arrangement function."""

    def test_returns_string(self, sample_notes):
        result = serialize_arrangement(sample_notes)
        assert isinstance(result, str)

    def test_valid_json(self, sample_notes):
        result = serialize_arrangement(sample_notes)
        parsed = json.loads(result)
        assert parsed is not None

    def test_output_is_dict_with_notes_key(self, sample_notes):
        result = serialize_arrangement(sample_notes)
        parsed = json.loads(result)
        assert isinstance(parsed, dict)
        assert "notes" in parsed

    def test_preserves_note_count(self, sample_notes):
        result = serialize_arrangement(sample_notes)
        parsed = json.loads(result)
        assert len(parsed["notes"]) == len(sample_notes)

    def test_adds_expected_midi(self, sample_notes):
        result = serialize_arrangement(sample_notes)
        parsed = json.loads(result)
        for note in parsed["notes"]:
            assert "expectedMidi" in note

    def test_low_e_string_midi(self, sample_notes):
        result = serialize_arrangement(sample_notes)
        parsed = json.loads(result)
        assert parsed["notes"][0]["expectedMidi"] == 45

    def test_a_string_midi(self, sample_notes):
        result = serialize_arrangement(sample_notes)
        parsed = json.loads(result)
        assert parsed["notes"][1]["expectedMidi"] == 48

    def test_high_e_string_midi(self, sample_notes):
        result = serialize_arrangement(sample_notes)
        parsed = json.loads(result)
        assert parsed["notes"][2]["expectedMidi"] == 71

    def test_time_is_float(self, sample_notes):
        result = serialize_arrangement(sample_notes)
        parsed = json.loads(result)
        for note in parsed["notes"]:
            assert isinstance(note["time"], float)

    def test_sus_is_float(self, sample_notes):
        result = serialize_arrangement(sample_notes)
        parsed = json.loads(result)
        for note in parsed["notes"]:
            assert isinstance(note["sus"], float)

    def test_preserves_other_keys(self):
        notes = [
            {"time": 0.0, "sus": 0.5, "string": 0, "fret": 5, "custom_key": "value"}
        ]
        result = serialize_arrangement(notes)
        parsed = json.loads(result)
        assert parsed["notes"][0]["custom_key"] == "value"


class TestStandardETuning:
    """Tests for standard E tuning constants."""

    def test_tuning_length(self):
        assert len(STANDARD_E_TUNING) == 6

    def test_low_e_string(self):
        assert STANDARD_E_TUNING[0] == 40

    def test_a_string(self):
        assert STANDARD_E_TUNING[1] == 45

    def test_d_string(self):
        assert STANDARD_E_TUNING[2] == 50

    def test_g_string(self):
        assert STANDARD_E_TUNING[3] == 55

    def test_b_string(self):
        assert STANDARD_E_TUNING[4] == 59

    def test_high_e_string(self):
        assert STANDARD_E_TUNING[5] == 64


class TestEdgeCases:
    """Tests for edge cases in serialize_arrangement."""

    def test_empty_notes(self):
        result = serialize_arrangement([])
        parsed = json.loads(result)
        assert parsed["notes"] == []

    def test_open_strings(self):
        notes = [{"time": 0.0, "sus": 0.5, "string": 0, "fret": 0}]
        result = serialize_arrangement(notes)
        parsed = json.loads(result)
        assert parsed["notes"][0]["expectedMidi"] == 40

    def test_high_fret(self):
        notes = [{"time": 0.0, "sus": 0.5, "string": 0, "fret": 24}]
        result = serialize_arrangement(notes)
        parsed = json.loads(result)
        assert parsed["notes"][0]["expectedMidi"] == 64

    def test_string_tuning_all_strings(self):
        for string_idx, open_midi in enumerate(STANDARD_E_TUNING):
            notes = [{"time": 0.0, "sus": 0.5, "string": string_idx, "fret": 0}]
            result = serialize_arrangement(notes)
            parsed = json.loads(result)
            assert parsed["notes"][0]["expectedMidi"] == open_midi

    @pytest.mark.parametrize("string_idx", [-1, 6])
    def test_invalid_string_index_raises_value_error(self, string_idx):
        notes = [{"time": 0.0, "sus": 0.5, "string": string_idx, "fret": 0}]
        with pytest.raises(ValueError):
            serialize_arrangement(notes)


class TestFloatConversion:
    """Tests for float conversion of time and sus fields."""

    def test_int_time_converted_to_float(self):
        notes = [{"time": 0, "sus": 0, "string": 0, "fret": 0}]
        result = serialize_arrangement(notes)
        parsed = json.loads(result)
        assert isinstance(parsed["notes"][0]["time"], float)
        assert isinstance(parsed["notes"][0]["sus"], float)

    def test_string_time_converted_to_float(self):
        notes = [{"time": "0.5", "sus": "1.0", "string": 0, "fret": 0}]
        result = serialize_arrangement(notes)
        parsed = json.loads(result)
        assert parsed["notes"][0]["time"] == 0.5
        assert parsed["notes"][0]["sus"] == 1.0


class TestSerializeNotation:
    """Tests for staff score notation serialization (FeedPak §7.6)."""

    def test_serialize_notation(self, sample_notes):
        from src.formatting.chart_serializer import serialize_notation

        json_str = serialize_notation(sample_notes, key_signature="G", clef="treble")
        parsed = json.loads(json_str)

        assert parsed["key_signature"] == "G"
        assert parsed["clef"] == "treble"
        assert len(parsed["notes"]) == 3
        assert parsed["notes"][0]["pitch"] == 45.0


class TestSerializeTimeline:
    """Tests for song timeline serialization."""

    def test_serialize_timeline_defaults(self):
        from src.formatting.chart_serializer import serialize_timeline

        json_str = serialize_timeline()
        parsed = json.loads(json_str)

        assert "measures" in parsed
        assert "time_signatures" in parsed
        assert "tempos" in parsed
        assert parsed["tempos"][0]["bpm"] == 120.0


class TestAliasHandling:
    """Tests for t/d alias key support in serialize_arrangement."""

    def test_accepts_t_d_aliases(self):
        notes = [{"t": 1.5, "d": 0.25, "string": 0, "fret": 5}]
        result = serialize_arrangement(notes)
        parsed = json.loads(result)
        assert parsed["notes"][0]["time"] == 1.5
        assert parsed["notes"][0]["sus"] == 0.25

    def test_emits_wire_keys_and_removes_duration_alias(self):
        notes = [{"t": 1.5, "d": 0.25, "string": 0, "fret": 5}]
        result = serialize_arrangement(notes)
        parsed = json.loads(result)
        assert parsed["notes"][0]["t"] == 1.5
        assert parsed["notes"][0]["s"] == 0
        assert parsed["notes"][0]["f"] == 5
        assert "d" not in parsed["notes"][0]

    def test_conflicting_aliases_are_rejected(self):
        notes = [
            {"time": 2.0, "sus": 0.5, "t": 99.0, "d": 99.0, "string": 0, "fret": 0}
        ]
        with pytest.raises(ValueError, match="Conflicting note aliases"):
            serialize_arrangement(notes)

    def test_player_wire_fields_preserve_full_song(self) -> None:
        """Keep late notes playable through the FeedBack wire reader contract."""
        notes = [
            {"time": 0.209, "sus": 0.0464, "string": 2, "fret": 9},
            {"time": 65.0, "sus": 0.5, "string": 5, "fret": 7},
            {"time": 126.4094, "sus": 0.2, "string": 3, "fret": 5},
        ]
        payload = json.loads(serialize_arrangement(notes))
        decoded = [
            (
                float(note.get("t", 0.0)),
                int(note.get("s", 0)),
                int(note.get("f", 0)),
                float(note.get("sus", 0.0)),
            )
            for note in payload["notes"]
        ]
        assert decoded == [
            (0.209, 2, 9, 0.0464),
            (65.0, 5, 7, 0.5),
            (126.4094, 3, 5, 0.2),
        ]
        assert "t" not in notes[0]


class TestSerializeLyrics:
    """Tests for serialize_lyrics dict wrapper output."""

    def test_output_is_dict_with_lyrics_key(self):
        from src.formatting.chart_serializer import serialize_lyrics

        syllables = [{"t": 0.0, "d": 0.5, "w": "hello"}]
        result = serialize_lyrics(syllables)
        parsed = json.loads(result)
        assert isinstance(parsed, dict)
        assert "lyrics" in parsed
        assert len(parsed["lyrics"]) == 1

    def test_empty_lyrics(self):
        from src.formatting.chart_serializer import serialize_lyrics

        result = serialize_lyrics([])
        parsed = json.loads(result)
        assert parsed["lyrics"] == []


class TestBeatGridAndNoteNames:
    """Tests for FeedBack beat-grid and note-name metadata."""

    def test_serialize_arrangement_emits_note_names_and_beats(self, sample_notes):
        result = serialize_arrangement(sample_notes)
        parsed = json.loads(result)
        assert [n["noteName"] for n in parsed["notes"]] == ["A2", "C3", "B4"]
        assert "beats" in parsed
        assert len(parsed["beats"]) >= 4
        assert parsed["beats"][0]["measure"] == 1
        assert parsed["beats"][1]["measure"] == -1

    def test_build_beat_grid_from_audio_beats(self):
        from src.formatting.chart_serializer import build_beat_grid

        grid = build_beat_grid([0.5, 1.0, 1.5, 2.0, 2.5], beats_per_measure=4)
        assert grid[0]["time"] == 0.0
        assert grid[0]["measure"] == 1
        assert grid[4]["measure"] == 2
        assert grid[1]["measure"] == -1

    def test_build_beat_grid_doubles_half_time_beats(self):
        from src.formatting.chart_serializer import build_beat_grid

        # ~55.6 BPM (1.08 s/beat) should double to ~111.1 BPM (0.54 s/beat)
        raw = [0.0, 1.08, 2.16, 3.24, 4.32]
        grid = build_beat_grid(raw, beats_per_measure=4)
        times = [b["time"] for b in grid]
        assert len(times) == 9
        assert times[1] == pytest.approx(0.54, abs=1e-3)
        assert times[2] == pytest.approx(1.08, abs=1e-3)
        assert grid[4]["measure"] == 2
        assert grid[8]["measure"] == 3

    def test_build_beat_grid_extends_truncated_beats_to_duration(self):
        from src.formatting.chart_serializer import build_beat_grid

        grid = build_beat_grid([0.0, 0.5, 1.0], duration=3.0, beats_per_measure=4)
        assert grid[-1]["time"] >= 3.0
        assert any(b["measure"] == 2 for b in grid)

    def test_build_beat_grid_fallback_doubles_slow_bpm(self):
        from src.formatting.chart_serializer import build_beat_grid

        grid = build_beat_grid(None, bpm=55.0, duration=4.0, beats_per_measure=4)
        step = grid[1]["time"] - grid[0]["time"]
        assert step == pytest.approx(60.0 / 110.0, abs=1e-3)


def test_tempo_boundary_avoids_roundoff_subdivision() -> None:
    """Preserve beats at the exact floor while subdividing slower input."""
    from src.formatting.chart_serializer import _normalize_beat_times

    for tempo, count in ((69.99, 33), (70, 17), (70.01, 17)):
        times = [i * 60 / tempo for i in range(17)]
        assert len(_normalize_beat_times(times)[0]) == count
