"""Unit tests for all 6 arrangement enhancer features (sections, tones, backing, DD, bass/rhythm, XML/MusicXML I/O)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import soundfile as sf

from src.ml.chart_arrangement_enhancer import (
    BASS_STANDARD_OPEN_MIDI,
    BASS_TUNING_OFFSETS_6STR,
    build_guitarless_backing_audio,
    build_rhythm_arrangement_notes,
    detect_section_guitar_tones,
    export_musicxml,
    generate_dynamic_difficulty_levels,
    import_and_align_external_tab,
    segment_song_sections,
    transcribe_bass_arrangement_from_stem,
    transcribe_loop_build_intro_notes,
)
from src.ml.lead_tab_refiner import STANDARD_OPEN_MIDI
from src.ml.phase_a_pipeline import (
    load_tart_jams_notes,
    run_phase_a_guitar_refinement,
)
from src.ml.tab_note_utils import (
    match_notes_f1,
    serialize_feedback_arrangement_notes,
    set_time_dur_sf,
    write_validated_feedpak,
)
from src.studio.chart_studio import StudioExportRequest, export_studio_tab_formats


def _synth_tone(
    audio: np.ndarray,
    sr: int,
    start_sec: float,
    dur_sec: float,
    midi_pitch: int,
    amp_h1: float = 0.28,
    amp_h2: float = 0.12,
    amp_h3: float = 0.05,
) -> None:
    i0 = max(0, int(round(start_sec * sr)))
    i1 = min(len(audio), int(round((start_sec + dur_sec) * sr)))
    if i1 <= i0:
        return
    t = np.arange(i1 - i0, dtype=np.float32) / float(sr)
    f0 = 440.0 * (2.0 ** ((midi_pitch - 69) / 12.0))
    env = np.exp(-2.2 * t).astype(np.float32)
    wave = (
        amp_h1 * np.sin(2.0 * np.pi * f0 * t)
        + amp_h2 * np.sin(2.0 * np.pi * 2.0 * f0 * t)
        + amp_h3 * np.sin(2.0 * np.pi * 3.0 * f0 * t)
    ).astype(np.float32) * env
    audio[i0:i1] += wave


class TestChartArrangementEnhancer:
    """Verify section segmentation, tone presets, minus-one backing, DD levels, bass/rhythm, and XML/MusicXML I/O."""

    def test_segment_song_sections_identifies_intro_solo_and_outro(self) -> None:
        """Section segmenter should split a multi-phrase song into intro, body/solo, and outro."""
        beats = [
            {"time": float(i * 0.5), "measure": (i // 4) + 1 if i % 4 == 0 else 0}
            for i in range(120)
        ]
        notes: list[dict] = []
        # 0..14s: low chord intro
        for k in range(12):
            t = 1.0 + k * 1.0
            notes.append({"t": t, "d": 0.4, "string": 0, "fret": 3, "midi": 43})
            notes.append({"t": t, "d": 0.4, "string": 1, "fret": 5, "midi": 50})
        # 14..28s: verse chords
        for k in range(20):
            t = 14.5 + k * 0.6
            notes.append({"t": t, "d": 0.3, "string": 1, "fret": 2, "midi": 47})
            notes.append({"t": t, "d": 0.3, "string": 2, "fret": 4, "midi": 54})
        # 28..44s: high-register monophonic solo with bends/slides
        for k in range(36):
            t = 28.5 + k * 0.35
            f = 12 + (k % 4)
            notes.append(
                {
                    "t": t,
                    "d": 0.25,
                    "string": 4,
                    "fret": f,
                    "midi": 59 + f,
                    "techniques": ["bend"] if k % 5 == 0 else ["hammer_on"],
                }
            )
        # 44..58s: outro
        for k in range(8):
            t = 45.0 + k * 1.2
            notes.append({"t": t, "d": 0.5, "string": 0, "fret": 0, "midi": 40})

        sections = segment_song_sections(notes, beats=beats, duration=60.0)
        names = [s["name"] for s in sections]
        assert names[0] == "intro"
        assert "solo" in names
        assert names[-1] == "outro"

    def test_detect_section_guitar_tones_distinguishes_clean_and_high_gain_solo(
        self,
    ) -> None:
        """Tone detector should assign clean/crunch to low-harmonic sections and lead/distortion to rich harmonics."""
        sr = 22050
        audio = np.zeros(int(20.0 * sr), dtype=np.float32)
        notes = [
            {"t": 1.0, "d": 0.4, "string": 2, "fret": 2, "midi": 52},
            {"t": 2.0, "d": 0.4, "string": 3, "fret": 2, "midi": 57},
            {
                "t": 11.0,
                "d": 0.4,
                "string": 4,
                "fret": 12,
                "midi": 71,
                "techniques": ["bend"],
            },
            {
                "t": 12.0,
                "d": 0.4,
                "string": 5,
                "fret": 12,
                "midi": 76,
                "techniques": ["bend"],
            },
        ]
        # Clean fundamental-only in section 1
        _synth_tone(audio, sr, 1.0, 0.4, 52, amp_h1=0.35, amp_h2=0.02, amp_h3=0.005)
        _synth_tone(audio, sr, 2.0, 0.4, 57, amp_h1=0.35, amp_h2=0.02, amp_h3=0.005)
        # Heavy harmonic overtones in section 2 (solo)
        _synth_tone(audio, sr, 11.0, 0.4, 71, amp_h1=0.25, amp_h2=0.24, amp_h3=0.18)
        _synth_tone(audio, sr, 12.0, 0.4, 76, amp_h1=0.25, amp_h2=0.24, amp_h3=0.18)

        sections = [
            {"name": "verse", "number": 1, "time": 0.0},
            {"name": "solo", "number": 1, "time": 10.0},
        ]
        tones = detect_section_guitar_tones(notes, sections, audio, sr)
        assert len(tones) == 2
        assert tones[0]["preset"] == "clean_chorus"
        assert tones[1]["preset"] in ("high_gain_lead", "delay_solo_lead")
        assert tones[1]["gain_db"] > tones[0]["gain_db"]

    def test_build_guitarless_backing_audio_stem_sum_and_spectral_subtraction(
        self, tmp_path: Path
    ) -> None:
        """Minus-one backing builder should support both non-guitar stem summation and STFT subtraction."""
        sr = 22050
        t = np.arange(sr, dtype=np.float32) / float(sr)
        drums = 0.25 * np.sin(2.0 * np.pi * 110.0 * t)
        bass = 0.25 * np.sin(2.0 * np.pi * 55.0 * t)
        guitar = 0.35 * np.sin(2.0 * np.pi * 440.0 * t)
        mix = np.stack([drums + bass + guitar, drums + bass + guitar], axis=-1).astype(
            np.float32
        )
        g_stereo = np.stack([guitar, guitar], axis=-1).astype(np.float32)

        # Mode 1: stems_map sum
        d_path = tmp_path / "drums.wav"
        b_path = tmp_path / "bass.wav"
        sf.write(str(d_path), drums, sr)
        sf.write(str(b_path), bass, sr)
        back_sum, meta_sum = build_guitarless_backing_audio(
            mix,
            g_stereo,
            stems_map={"drums": str(d_path), "bass": str(b_path)},
            sample_rate=sr,
        )
        assert meta_sum["mode"] == "non_guitar_stem_sum"
        assert back_sum.shape == mix.shape

        # Mode 2: spectral subtraction fallback
        back_sub, meta_sub = build_guitarless_backing_audio(
            mix, g_stereo, stems_map=None, sample_rate=sr
        )
        assert meta_sub["mode"] == "spectral_guitar_subtraction"
        # Guitar 440 Hz energy should be strongly attenuated relative to mix
        assert float(np.std(back_sub)) < float(np.std(mix)) * 0.85

    def test_generate_dynamic_difficulty_levels_monotonic_supersets(self) -> None:
        """Dynamic difficulty generator must emit 5 levels with strictly non-decreasing note counts."""
        notes = [
            {
                "t": round(i * 0.12, 4),
                "d": 0.10,
                "string": 3,
                "fret": 5 + (i % 4),
                "midi": 60 + (i % 4),
                "techniques": ["hammer_on"] if i % 2 == 1 else [],
            }
            for i in range(30)
        ]
        beats = [{"time": round(i * 0.48, 4), "measure": i + 1} for i in range(8)]
        levels = generate_dynamic_difficulty_levels(notes, beats=beats)
        assert len(levels) == 5
        counts = [lvl["note_count"] for lvl in levels]
        assert counts[0] >= 1
        assert counts == sorted(counts)
        assert counts[-1] == len(notes)
        # Level 1 strips techniques; Level 5 preserves them
        assert all("techniques" not in n for n in levels[0]["notes"])
        assert any("techniques" in n for n in levels[4]["notes"])

    def test_generate_dynamic_difficulty_levels_strips_diagnostic_bloat(self) -> None:
        """DD level notes should keep only playable fields and drop internal ML/DSP diagnostics."""
        notes = [
            {
                "t": round(i * 0.2, 4),
                "d": 0.15,
                "string": 2,
                "fret": 7,
                "midi": 57,
                "layer": "lead_foreground",
                "techniques": ["vibrato"],
                "rms_db": -18.2,
                "h1_db": -21.0,
                "cqt_db": -11.4,
                "audiofret_probs": {"2,7": 0.9, "3,2": 0.1},
                "technique_probs": {"vibrato": 0.85, "bend": 0.02},
            }
            for i in range(12)
        ]
        beats = [{"time": round(i * 0.5, 4), "measure": i + 1} for i in range(6)]
        levels = generate_dynamic_difficulty_levels(notes, beats=beats)
        assert levels[-1]["note_count"] == len(notes)
        for lvl in levels:
            for note in lvl["notes"]:
                assert "rms_db" not in note
                assert "h1_db" not in note
                assert "cqt_db" not in note
                assert "audiofret_probs" not in note
                assert "technique_probs" not in note
                assert {"t", "d", "string", "fret", "midi"} <= set(note.keys())
        assert levels[-1]["notes"][0]["techniques"] == ["vibrato"]
        assert "techniques" not in levels[0]["notes"][0]

    def test_transcribe_bass_and_rhythm_arrangements(self) -> None:
        """Bass transcriber should decode E1..G2 fundamentals onto strings 0..3 with [-12]*6 tuning offsets."""
        sr = 22050
        bass_audio = np.zeros(int(2.2 * sr), dtype=np.float32)
        # Synthesize E1 (MIDI 28), A1 (MIDI 33), D2 (MIDI 38), G2 (MIDI 43)
        for idx, pitch in enumerate((28, 33, 38, 43)):
            _synth_tone(
                bass_audio,
                sr,
                0.20 + idx * 0.45,
                0.30,
                pitch,
                amp_h1=0.45,
                amp_h2=0.15,
            )
        bass_notes, bass_offsets = transcribe_bass_arrangement_from_stem(
            bass_audio, sr, duration=2.2
        )
        assert bass_offsets == BASS_TUNING_OFFSETS_6STR
        assert len(bass_notes) >= 3
        assert all(0 <= int(n["string"]) <= 3 for n in bass_notes)
        for n in bass_notes:
            s = int(n["string"])
            f = int(n["fret"])
            assert int(BASS_STANDARD_OPEN_MIDI[s]) + f == int(n["midi"])

        rhythm_notes = build_rhythm_arrangement_notes(
            [
                {"t": 0.2, "d": 0.3, "string": 0, "fret": 3, "midi": 43},
                {"t": 0.2, "d": 0.3, "string": 1, "fret": 5, "midi": 50},
            ],
            np.zeros(sr, dtype=np.float32),
            sr,
        )
        assert len(rhythm_notes) == 2

    def test_musicxml_round_trip(self, tmp_path: Path) -> None:
        """MusicXML export should round-trip through external tab import and Studio export."""
        sr = 22050
        true_times = [0.30, 0.75, 1.20, 1.65]
        pitches = [52, 55, 57, 59]
        notes = [
            {
                "t": round(t_val, 4),
                "d": 0.25,
                "string": 2,
                "fret": p_val - STANDARD_OPEN_MIDI[2],
                "midi": p_val,
                "techniques": ["hammer_on"]
                if idx == 1
                else (["bend"] if idx == 3 else []),
            }
            for idx, (t_val, p_val) in enumerate(zip(true_times, pitches))
        ]
        beats = [{"time": 0.0, "measure": 1}, {"time": 2.0, "measure": 2}]

        mxml = export_musicxml(
            notes,
            beats,
            title="Test Song",
            artist="Test Artist",
        )
        mxml_path = tmp_path / "test_lead.musicxml"
        mxml_path.write_text(mxml, encoding="utf-8")
        imported_mxml = import_and_align_external_tab(mxml_path, None, sr)
        assert len(imported_mxml["notes"]) == 4

        studio_out = export_studio_tab_formats(
            StudioExportRequest(
                notes=notes,
                beats=beats,
                title="Test Song",
                artist="Test Artist",
            )
        )
        assert '<score-partwise version="4.0">' in studio_out["musicxml"]

    def test_tab_note_utils_and_phase_a_pipeline_service(self, tmp_path: Path) -> None:
        """Shared tab_note_utils and unified Phase-A refinement service should serialize, validate, and refine."""
        n0 = set_time_dur_sf(
            {"time": 0.1, "sus": 0.2, "s": 2, "f": 5}, 0.25, 0.30, 3, 7
        )
        assert n0["t"] == 0.25 and n0["time"] == 0.25
        assert n0["string"] == 3 and n0["s"] == 3

        f1, prec, rec = match_notes_f1(
            [{"t": 0.25, "midi": 62, "string": 3, "fret": 7}],
            [{"t": 0.26, "midi": 62, "string": 3, "fret": 7}],
            require_sf=True,
        )
        assert f1 == 1.0 and prec == 1.0 and rec == 1.0

        jams_path = tmp_path / "tart.jams"
        jams_path.write_text(
            json.dumps(
                {
                    "annotations": [
                        {
                            "namespace": "tab_note",
                            "data": [
                                {
                                    "time": 0.20,
                                    "duration": 0.25,
                                    "value": {"string": 3, "fret": 7, "pitch": 62},
                                }
                            ],
                        }
                    ]
                }
            ),
            encoding="utf-8",
        )
        loaded_jams = load_tart_jams_notes(jams_path)
        assert len(loaded_jams) == 1
        assert loaded_jams[0]["string"] == 3 and loaded_jams[0]["fret"] == 7

        sr = 22050
        audio = np.zeros(int(1.5 * sr), dtype=np.float32)
        _synth_tone(audio, sr, 0.20, 0.25, 62, amp_h1=0.40)
        wav_path = tmp_path / "mix.wav"
        sf.write(str(wav_path), audio, sr)

        phase_a_res = run_phase_a_guitar_refinement(
            wav_path,
            tmp_path / "work",
            raw_tart_notes=loaded_jams,
            use_roformer=False,
            lead_rhythm_sep="off",
            looper_mode="off",
            use_yourmt3=False,
        )
        assert len(phase_a_res["notes"]) == 1

        wire_notes = serialize_feedback_arrangement_notes(
            phase_a_res["notes"], duration=1.5
        )
        pak_path = write_validated_feedpak(
            tmp_path / "validated.feedpak",
            {
                "title": "T",
                "artist": "A",
                "duration": 1.5,
                "feedpak_version": "1.2.0",
                "stems": [
                    {"id": "guitar", "file": "stems/guitar.wav", "default": True}
                ],
                "arrangements": [
                    {
                        "id": "lead",
                        "name": "Lead",
                        "type": "lead",
                        "file": "arrangements/lead.json",
                        "tuning": [0, 0, 0, 0, 0, 0],
                        "capo": 0,
                    }
                ],
            },
            {
                "arrangements/lead.json": {
                    "name": "Lead",
                    "tuning": [0, 0, 0, 0, 0, 0],
                    "capo": 0,
                    "notes": wire_notes,
                    "beats": [{"time": 0.0, "measure": 1}],
                }
            },
            stem_files={"stems/guitar.wav": wav_path},
        )
        assert pak_path.is_file()

    def test_transcribe_loop_build_intro_notes_populates_rhythm_and_bass_build_layers(
        self,
    ) -> None:
        """Looper songs should populate Cycle 0 (loop_build_rhythm) and Cycle 1 (loop_build_bass) before the solo."""
        sr = 22050
        audio = np.zeros(int(14.0 * sr), dtype=np.float32)
        # Cycle 0 (0..6s): rhythm chords (E3 + B3)
        for k in range(5):
            _synth_tone(audio, sr, 0.4 + k * 1.1, 0.35, 52, amp_h1=0.35)
            _synth_tone(audio, sr, 0.4 + k * 1.1, 0.35, 59, amp_h1=0.30)
        # Cycle 1 (6..12s): Cycle 0 repeat + added low bassline overdub (E2..A2)
        audio[int(6.0 * sr) : int(12.0 * sr)] = audio[0 : int(6.0 * sr)]
        for k in range(5):
            _synth_tone(audio, sr, 6.4 + k * 1.1, 0.35, 40 + (k % 3) * 2, amp_h1=0.45)

        # Lead solo starts at t = 12.2s
        existing_lead = [
            {
                "t": 12.2,
                "d": 0.4,
                "string": 5,
                "fret": 12,
                "midi": 76,
                "layer": "lead_foreground",
            }
        ]
        combined, build_wins = transcribe_loop_build_intro_notes(
            existing_lead,
            audio,
            sr,
        )
        layers = {n.get("layer") for n in combined}
        assert len(build_wins) == 2
        assert "loop_build_rhythm" in layers
        assert "loop_build_bass" in layers
        assert "lead_foreground" in layers
        sections = segment_song_sections(combined, duration=14.0)
        sec_names = [s["name"] for s in sections]
        assert "loop_build_rhythm" in sec_names or "loop_build_bass" in sec_names
