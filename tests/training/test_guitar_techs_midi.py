"""Source MIDI clock, mapping and preservation contract."""

from __future__ import annotations

import io
import mido
import pytest

from src.training.guitar_techs_midi import read_guitar_techs_midi

TUNING = [40, 45, 50, 55, 59, 64]


def fixture() -> mido.MidiFile:
    midi = mido.MidiFile(type=1, ticks_per_beat=480)
    midi.tracks.append(mido.MidiTrack([mido.MetaMessage("track_name", name="fixture")]))
    for name in ["e", "B", "G", "D", "A", "E"]:
        midi.tracks.append(mido.MidiTrack([mido.MetaMessage("track_name", name=name)]))
    return midi


def read(midi: mido.MidiFile, tuning: list[int] = TUNING) -> dict:
    stream = io.BytesIO()
    midi.save(file=stream)
    return read_guitar_techs_midi(stream.getvalue(), open_string_midi=tuning)


class TestGuitarTechsMidi:
    def test_global_tempo_and_trailing_silence(self):
        midi = fixture()
        midi.tracks[0].extend(
            [
                mido.MetaMessage("set_tempo", tempo=500000),
                mido.MetaMessage("set_tempo", tempo=1000000, time=480),
                mido.MetaMessage("end_of_track", time=960),
            ]
        )
        midi.tracks[1].extend(
            [
                mido.Message("note_on", channel=0, note=64, velocity=90, time=240),
                mido.Message("note_off", channel=0, note=64, time=720),
            ]
        )
        result = read(midi)
        note = result["notes"][0]
        assert note["time"] == pytest.approx(0.25)
        assert note["sus"] == pytest.approx(1.25)
        assert note["string"] == 5 and note["fret"] == 0
        assert result["midi_end_seconds"] == pytest.approx(2.5)
        assert result["source_tuning_verified"] is False
        assert result["admitted_for_evaluation"] is False

    def test_reverse_string_mapping_and_explicit_tuning(self):
        midi = fixture()
        for channel, pitch in enumerate(reversed(TUNING)):
            midi.tracks[channel + 1].extend(
                [
                    mido.Message("note_on", channel=channel, note=pitch, velocity=80),
                    mido.Message(
                        "note_on", channel=channel, note=pitch, velocity=0, time=480
                    ),
                ]
            )
        result = read(midi)
        assert [
            (n["string"], n["fret"], n["source_channel"]) for n in result["notes"]
        ] == [(i, 0, 5 - i) for i in range(6)]
        assert read(midi, [38, 45, 50, 55, 59, 64])["notes"][0]["fret"] == 2

    def test_overlaps_and_unsupported_notes_are_retained(self):
        midi = fixture()
        midi.tracks[1].extend(
            [
                mido.Message("note_on", channel=0, note=63, velocity=80),
                mido.Message("note_on", channel=0, note=85, velocity=80, time=240),
                mido.Message("note_off", channel=0, note=63, time=240),
                mido.Message("note_off", channel=0, note=85, time=240),
            ]
        )
        result = read(midi)
        assert [n["fret"] for n in result["notes"]] == [-1, 21]
        assert result["audit"] == dict(
            paired_notes=2,
            same_string_overlaps=1,
            maximum_overlap_seconds=0.25,
            unsupported_fret_events=2,
        )
        assert [n["sus"] for n in result["notes"]] == [0.5, 0.5]

    @pytest.mark.parametrize("kind", ["channel", "missing", "duplicate", "unknown"])
    def test_mapping_rejected(self, kind):
        midi = fixture()
        if kind == "channel":
            midi.tracks[1].append(
                mido.Message("note_on", channel=1, note=64, velocity=80)
            )
        elif kind == "missing":
            midi.tracks.pop()
        elif kind == "duplicate":
            midi.tracks.append(
                mido.MidiTrack([mido.MetaMessage("track_name", name="e")])
            )
        else:
            midi.tracks[1][0] = mido.MetaMessage("track_name", name="guitar")
        with pytest.raises(ValueError):
            read(midi)

    @pytest.mark.parametrize("kind", ["off", "unclosed", "duplicate", "zero"])
    def test_ambiguous_or_incomplete_pairing_rejected(self, kind):
        midi = fixture()
        track = midi.tracks[1]
        if kind == "off":
            track.append(mido.Message("note_off", channel=0, note=64))
        else:
            track.append(mido.Message("note_on", channel=0, note=64, velocity=80))
            if kind == "duplicate":
                track.append(
                    mido.Message("note_on", channel=0, note=64, velocity=80, time=10)
                )
            if kind == "zero":
                track.append(mido.Message("note_off", channel=0, note=64))
        with pytest.raises(ValueError):
            read(midi)

    @pytest.mark.parametrize(
        "message",
        [
            mido.Message("control_change", control=64, value=127),
            mido.Message("pitchwheel", pitch=1),
            mido.Message("sysex", data=[1]),
        ],
    )
    def test_expression_requires_separate_contract(self, message):
        midi = fixture()
        midi.tracks[1].append(message)
        with pytest.raises(ValueError):
            read(midi)

    def test_clock_and_file_validation(self):
        midi = fixture()
        midi.type = 0
        midi.tracks = midi.tracks[:1]
        with pytest.raises(ValueError, match="type-1"):
            read(midi)
        midi = fixture()
        midi.ticks_per_beat = 0
        with pytest.raises(ValueError):
            read(midi)
        midi = fixture()
        midi.tracks[0].append(mido.MetaMessage("set_tempo", tempo=500000))
        midi.tracks[1].append(mido.MetaMessage("set_tempo", tempo=1000000))
        with pytest.raises(ValueError):
            read(midi)
        with pytest.raises(ValueError):
            read_guitar_techs_midi(b"bad", open_string_midi=TUNING)
        for tuning in [[], [True, 45, 50, 55, 59, 64], [128, 45, 50, 55, 59, 64]]:
            with pytest.raises(ValueError):
                read(fixture(), tuning)
