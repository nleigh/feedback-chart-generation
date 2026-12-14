"""Vocal arrangement must follow phrases without stealing new instrumental leads."""

from __future__ import annotations

import numpy as np
import pytest

from src.ml.vocal_melody import (
    arrange_vocal_phrases,
    blend_arrangement_audio,
    loop_similarity,
    vocal_notes_from_frames,
)

OPEN = [40, 45, 50, 55, 59, 64]


def instruments() -> list[dict]:
    """Create a repeating instrumental line with an identifiable intro."""
    return [
        dict(
            t=float(i),
            d=0.5,
            midi=60 + i % 4,
            string=3,
            fret=5 + i % 4,
            layer="loop_build_rhythm" if i < 4 else "lead_foreground",
        )
        for i in range(24)
    ]


def vocals(start: float = 10.2) -> list[dict]:
    """Create a confidently sung two-note phrase."""
    return [
        dict(t=start, d=0.4, midi=67, voiced_probability=0.9, vocal_rms=1.0),
        dict(t=start + 0.6, d=0.5, midi=69, voiced_probability=0.9, vocal_rms=1.0),
    ]


def arrange(
    notes: list[dict], voice: list[dict], *, audio: np.ndarray | None = None, **kwargs
) -> tuple:
    """Evaluate selection against a phase-safe repeating instrumental signal."""
    t = np.arange(24 * 4000) / 4000
    mono = np.sin(2 * np.pi * 220 * t)
    if audio is None:
        audio = np.stack((mono, -mono), axis=1)
    return arrange_vocal_phrases(
        notes,
        voice,
        instrumental_audio=audio,
        sample_rate=4000,
        loop_report={
            "loop_detected": True,
            "loop_period_sec": 4,
            "build_layer_windows": [{"end_sec": 4}],
        },
        open_midi=OPEN,
        **kwargs,
    )


class TestVocalMelody:
    """Verify selection, source identity, rests, intro preservation and QA audio."""

    def test_repeating_backing_follows_whole_sung_phrase(self) -> None:
        original = instruments()
        result, report = arrange(original, vocals())
        assert report["inserted"] == 2
        assert report["superseded"] == 1
        assert [n for n in result if n["t"] < 4] == original[:4]
        sung = [n for n in result if n.get("layer") == "vocal_to_guitar"]
        assert [n["source_midi"] for n in sung] == [67, 69]
        assert all(OPEN[n["string"]] + n["fret"] == n["midi"] for n in sung)
        assert any(n["t"] == 12 for n in result)
        assert all(n.get("layer") != "vocal_to_guitar" for n in original)

    def test_new_instrumental_lead_is_preserved(self) -> None:
        notes = instruments() + [
            dict(t=10.3 + i * 0.15, d=0.1, midi=74 + i, string=5, fret=10 + i)
            for i in range(5)
        ]
        _, report = arrange(notes, vocals())
        assert report["inserted"] == 0

    def test_short_new_lead_inside_a_vocal_phrase_keeps_the_handoff(self) -> None:
        time = np.arange(24 * 4000) / 4000
        backing = np.sin(2 * np.pi * 220 * time)
        novel = (time >= 11.2) & (time < 11.35)
        backing[novel] = np.sin(2 * np.pi * 660 * time[novel])
        new_attack = dict(
            t=11.2, d=0.15, midi=76, string=5, fret=12, layer="lead_foreground"
        )
        repetitions = [
            dict(t=t, d=0.1, midi=64, string=4, fret=5, layer="lead_foreground")
            for t in (6.6, 10.6, 14.6)
        ]
        notes = [*instruments(), *repetitions, new_attack]
        phrase = [
            *vocals(),
            dict(t=11.35, d=0.55, midi=71, voiced_probability=0.9, vocal_rms=1.0),
        ]

        result, report = arrange(notes, phrase, audio=backing)

        assert report["phrases"][0]["instrument_repeat_similarity"] >= 0.90
        assert report["phrases"][0]["protected_lead"]["attack"] == 11.2
        assert report["intervals"] == [(10.2, 11.2)]
        assert new_attack in result
        assert [
            n["source_midi"] for n in result if n.get("layer") == "vocal_to_guitar"
        ] == [67, 69]
        assert arrange(notes, phrase, audio=backing, mode="vocal")[1]["inserted"] == 3

    def test_adaptive_tail_crosses_repetition_but_not_a_new_guitar_attack(self) -> None:
        t = np.arange(24 * 50) * 0.02
        active = (t >= 10.8) & (t < 11.8)
        frames = dict(
            t=t,
            f0=np.where(active, 440.0, 0),
            rms=np.where(active, 0.10, 0),
            voiced=active,
            prob=np.where(t < 11.3, 0.9, 0.4),
        )
        notes = instruments()
        for start in (7.4, 11.4, 15.4):
            notes.append(
                dict(
                    t=start,
                    d=0.1,
                    midi=64,
                    string=4,
                    fret=5,
                    layer="lead_foreground",
                )
            )
        result, report = arrange(notes, vocals(), vocal_frames=frames)
        assert report["intervals"][0][1] == pytest.approx(11.8)
        assert all(n["t"] != 11.4 for n in result)
        assert [n for n in result if n["t"] < 4] == instruments()[:4]

        new_attack = dict(
            t=11.48, d=0.1, midi=76, string=5, fret=12, layer="lead_foreground"
        )
        result, report = arrange([*notes, new_attack], vocals(), vocal_frames=frames)
        assert report["intervals"][0][1] == 11.48
        assert new_attack in result
        assert report["phrases"][0]["tail"]["protected_attack"] == 11.48

    def test_faint_instrument_bleed_in_vocal_stem_is_rejected(self) -> None:
        voice = [dict(n, vocal_rms=0.001) for n in vocals()]
        assert arrange(instruments(), voice)[1]["inserted"] == 0

    def test_intro_and_instrument_override_preserved(self) -> None:
        original = instruments()
        assert arrange(original, vocals(1.2))[1]["inserted"] == 0
        assert arrange(original, vocals(), mode="instrument")[0] == original
        assert arrange(original, vocals(), mode="vocal")[1]["inserted"] == 2

    def test_no_detected_loop_preserves_instrument(self) -> None:
        result, report = arrange_vocal_phrases(
            instruments(),
            vocals(),
            instrumental_audio=np.zeros(4000),
            sample_rate=4000,
            loop_report={},
            open_midi=OPEN,
        )
        assert result == instruments() and report["inserted"] == 0

    def test_unpitched_and_low_confidence_voice_rejected(self) -> None:
        t = np.arange(100) * 0.02
        frames = dict(
            t=t,
            f0=np.full(100, 220.0),
            prob=np.full(100, 0.2),
            rms=np.full(100, 0.1),
            voiced=np.ones(100, dtype=bool),
        )
        assert vocal_notes_from_frames(frames) == []
        frames["prob"][:] = 0.9
        frames["voiced"][:] = False
        assert vocal_notes_from_frames(frames) == []
        frames["voiced"][:] = True
        notes = vocal_notes_from_frames(frames)
        assert len(notes) == 1 and notes[0]["midi"] == 57

    def test_silence_is_not_repeating_music(self) -> None:
        assert loop_similarity(np.zeros((80000, 2)), 4000, 8, 10, 4) == 0

    def test_qa_hears_selected_source_and_keeps_other_audio(self) -> None:
        instrumental = np.zeros((4000, 2), dtype=np.float32)
        vocal = np.ones_like(instrumental)
        mixed = blend_arrangement_audio(instrumental, vocal, 4000, [(0.25, 0.75)])
        assert np.all(mixed[1200:2800] == 1)
        assert np.all(mixed[:1000] == 0) and np.all(mixed[3000:] == 0)
        assert np.all(instrumental == 0)
        with pytest.raises(ValueError):
            blend_arrangement_audio(instrumental, vocal[:-1], 4000, [])

    def test_high_vocal_phrase_shifts_to_comfortable_lead_register(self) -> None:
        voice = [
            dict(t=10.2, d=0.4, midi=79, voiced_probability=0.9, vocal_rms=1.0),
            dict(t=10.8, d=0.4, midi=81, voiced_probability=0.9, vocal_rms=1.0),
        ]
        result, report = arrange(instruments(), voice)
        sung = [n for n in result if n.get("layer") == "vocal_to_guitar"]
        assert len(sung) == 2
        assert [n["source_midi"] for n in sung] == [79, 81]
        assert [n["arrangement_octave_shift"] for n in sung] == [-12, -12]
        assert [n["midi"] for n in sung] == [67, 69]
        assert report["phrases"][0]["octave_shift"] == -12
