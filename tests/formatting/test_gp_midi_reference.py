from __future__ import annotations

from pathlib import Path
from zipfile import ZipFile

import mido

from src.formatting.gp_midi_reference import compare_gp_midi


def _pair(path: Path, *, ambiguous: bool = False) -> tuple[Path, Path]:
    gp = path / "guitar.gp"
    midi = path / "guitar.mid"
    with ZipFile(gp, "w") as archive:
        archive.writestr(
            "Content/score.gpif",
            """<GPIF>
        <MasterTrack><Tracks>0</Tracks></MasterTrack>
        <Tracks><Track id="0"><Name>Guitar</Name><Staves><Staff><Properties>
          <Property name="Tuning"><Pitches>40 45 50 55 59 64</Pitches></Property>
        </Properties></Staff></Staves></Track></Tracks>
        <MasterBars><MasterBar><Time>2/4</Time><Bars>0</Bars></MasterBar></MasterBars>
        <Bars><Bar id="0"><Voices>0 -1</Voices></Bar></Bars>
        <Voices><Voice id="0"><Beats>0 1 2 3</Beats></Voice></Voices>
        <Beats>
          <Beat id="0"><Rhythm ref="0"/><Notes>0</Notes></Beat>
          <Beat id="1"><Rhythm ref="0"/><Notes>1</Notes></Beat>
          <Beat id="2"><Rhythm ref="0"/><Notes>2</Notes></Beat>
          <Beat id="3"><Rhythm ref="0"/></Beat>
        </Beats>
        <Notes>
          <Note id="0"><Properties>
            <Property name="Fret"><Fret>0</Fret></Property>
            <Property name="String"><String>0</String></Property>
            <Property name="Midi"><Number>40</Number></Property>
            <Property name="Muted"><Enable/></Property>
          </Properties></Note>
          <Note id="1"><Properties>
            <Property name="Fret"><Fret>0</Fret></Property>
            <Property name="String"><String>0</String></Property>
            <Property name="Midi"><Number>40</Number></Property>
            <Property name="PalmMuted"><Enable/></Property>
          </Properties></Note>
          <Note id="2"><Tie destination="true"/></Note>
        </Notes>
        <Rhythms><Rhythm id="0"><NoteValue>Eighth</NoteValue></Rhythm></Rhythms>
        </GPIF>""",
        )
    song = mido.MidiFile(ticks_per_beat=480)
    track = song.add_track("Guitar")
    if ambiguous:
        track.append(mido.MetaMessage("set_tempo", tempo=200000))
        track.append(mido.Message("note_on", note=40, time=120))
    else:
        track.append(mido.Message("note_on", note=40))
        track.append(mido.MetaMessage("set_tempo", tempo=300000, time=120))
        track.append(mido.Message("note_on", note=40, time=120))
        track.append(mido.Message("note_on", note=42, time=240))
    song.save(midi)
    return gp, midi


def test_dead_string_does_not_supply_open_string_harmony(tmp_path: Path) -> None:
    gp, midi = _pair(tmp_path)
    result = compare_gp_midi(gp, midi, track_name="Guitar")
    assert len(result["muted"]) == 1
    assert result["muted"][0]["midi_placeholder"] == 40
    assert "midi" not in result["muted"][0]
    assert [(n["midi"], n["t"], n["palm_mute"]) for n in result["pitched"]] == [
        (40, 0.2, True)
    ]
    assert [n["midi"] for n in result["unmatched_midi"]] == [42]
    assert result["gp_attack_count"] == 2
    assert result["unmatched_gp_count"] == 0


def test_ambiguous_neighbor_does_not_become_a_pitched_candidate(tmp_path: Path) -> None:
    gp, midi = _pair(tmp_path, ambiguous=True)
    result = compare_gp_midi(gp, midi, track_name="Guitar")
    assert len(result["ambiguous"]) == 1
    assert result["muted"] == result["pitched"] == []
    assert result["unmatched_gp_count"] == 2
