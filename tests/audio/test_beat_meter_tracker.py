"""Focused unit tests for downbeat-aware beat repair and odd-meter Viterbi."""

from __future__ import annotations

import copy
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from src.audio.beat_meter_tracker import (
    decode_bar_viterbi,
    repair_beat_times,
    track_beats_and_meter,
)
from src.ml.chart_arrangement_enhancer import export_musicxml


def _synth_metered_audio(
    beat_times: list[float],
    downbeat_indices: set[int],
    *,
    sr: int = 22050,
    anti_phase_stereo: bool = False,
) -> np.ndarray:
    """Synthesize clear low-band kick accents + chord root changes on specified downbeats."""
    dur = (beat_times[-1] + 1.0) if beat_times else 2.0
    n_samples = int(round(dur * sr))
    mono = np.zeros(n_samples, dtype=np.float32)

    chord_roots = [130.81, 164.81, 174.61, 196.00]  # C3, E3, F3, G3
    chord_idx = -1
    for idx, t_val in enumerate(beat_times):
        is_db = idx in downbeat_indices
        if is_db:
            chord_idx = (chord_idx + 1) % len(chord_roots)
        s0 = int(round(t_val * sr))
        # Kick / percussion pulse
        kick_len = min(int(0.08 * sr), max(0, n_samples - s0))
        if kick_len > 0:
            tk = np.arange(kick_len, dtype=np.float32) / float(sr)
            freq = 65.0 if is_db else 120.0
            amp = 0.70 if is_db else 0.12
            env = np.exp(-tk / 0.025)
            mono[s0 : s0 + kick_len] += (
                amp * env * np.sin(2.0 * np.pi * freq * tk)
            ).astype(np.float32)
        # Sustained chord tone across the beat
        t_next = beat_times[idx + 1] if idx + 1 < len(beat_times) else t_val + 0.5
        s1 = min(n_samples, int(round(t_next * sr)))
        if s1 > s0 and chord_idx >= 0:
            tc = np.arange(s1 - s0, dtype=np.float32) / float(sr)
            f0 = chord_roots[chord_idx]
            sig = (
                0.22 * np.sin(2.0 * np.pi * f0 * tc)
                + 0.14 * np.sin(2.0 * np.pi * (f0 * 1.25) * tc)
                + 0.10 * np.sin(2.0 * np.pi * (f0 * 1.50) * tc)
            )
            mono[s0:s1] += sig.astype(np.float32)

    if anti_phase_stereo:
        return np.stack([mono, -mono], axis=-1).astype(np.float32)
    return mono


class TestBeatMeterTracker:
    """Verify pulse repair, 4/4 vs 3/4 Viterbi, odd bars, phase lock, and XML exports."""

    def test_pickup_rotation_onto_chord_change_downbeat(self) -> None:
        """A 2-beat pickup with flat audio accents must rotate bar 1 onto chord-change downbeats."""
        sr = 22050
        ibi = 0.5
        # 2 pickup beats (0, 1) followed by 6 full 4/4 bars (beats 2..25).
        raw_beats = [round(i * ibi, 4) for i in range(26)]
        # Flat click audio gives low downbeat confidence (< 0.70) so harmonic phase lock triggers.
        n_samples = int(round((raw_beats[-1] + 1.0) * sr))
        flat_audio = np.zeros(n_samples, dtype=np.float32)
        for t_val in raw_beats:
            s0 = int(round(t_val * sr))
            seg_len = min(int(0.03 * sr), n_samples - s0)
            tk = np.arange(seg_len, dtype=np.float32) / float(sr)
            flat_audio[s0 : s0 + seg_len] += (
                0.35 * np.exp(-tk / 0.01) * np.sin(2.0 * np.pi * 100.0 * tk)
            ).astype(np.float32)

        # Bass/guitar notes change root strictly on beats 2, 6, 10, 14, 18, 22.
        bar_roots = [40, 45, 43, 47, 40, 45]
        notes: list[dict[str, float | int]] = [
            {"t": 0.0123, "d": 0.4, "midi": 40, "string": 0, "fret": 0},
            {"t": 0.5178, "d": 0.4, "midi": 40, "string": 0, "fret": 0},
        ]
        for bar_i, root_midi in enumerate(bar_roots):
            for step in range(4):
                beat_idx = 2 + bar_i * 4 + step
                notes.append(
                    {
                        "t": round(raw_beats[beat_idx] + 0.0137, 4),
                        "d": 0.4,
                        "midi": root_midi,
                        "string": 0,
                        "fret": root_midi - 40,
                    }
                )
        original_timestamps = [float(n["t"]) for n in copy.deepcopy(notes)]

        beats, meter_map = track_beats_and_meter(
            flat_audio,
            sr,
            raw_beat_times=raw_beats,
            notes=notes,
            duration=raw_beats[-1] + 0.5,
        )

        assert meter_map["base_meter"] == 4
        assert meter_map["downbeat_confidence"] < 0.70
        assert meter_map["phase_locked_by_harmony"] is True
        assert meter_map["harmonic_phase_shift"] > 0
        # Beats 0 and 1 are pickup (-1); beat 2 is measure 1.
        assert beats[0]["measure"] == -1
        assert beats[1]["measure"] == -1
        assert beats[2]["measure"] == 1
        assert beats[6]["measure"] == 2
        assert beats[10]["measure"] == 3
        # Note timestamps must be completely untouched to 0.0 ms.
        assert [float(n["t"]) for n in notes] == original_timestamps

    def test_waltz_3_4_vs_rock_4_4_discrimination(self) -> None:
        """Competing Viterbi must select 3/4 for waltz audio and 4/4 for rock audio."""
        sr = 22050
        ibi = 0.5

        waltz_beats = [round(i * ibi, 4) for i in range(36)]
        waltz_dbs = {i for i in range(0, 36, 3)}
        waltz_audio = _synth_metered_audio(waltz_beats, waltz_dbs, sr=sr)
        w_grid, w_map = track_beats_and_meter(
            waltz_audio, sr, raw_beat_times=waltz_beats, duration=waltz_beats[-1] + 0.5
        )
        assert w_map["base_meter"] == 3
        assert w_map["ll_3_4"] - w_map["ll_4_4"] >= 6.0
        w_db_indices = [i for i, b in enumerate(w_grid) if int(b["measure"]) > 0]
        assert w_db_indices[:6] == [0, 3, 6, 9, 12, 15]

        rock_beats = [round(i * ibi, 4) for i in range(40)]
        rock_dbs = {i for i in range(0, 40, 4)}
        rock_audio = _synth_metered_audio(
            rock_beats, rock_dbs, sr=sr, anti_phase_stereo=True
        )
        r_grid, r_map = track_beats_and_meter(
            rock_audio, sr, raw_beat_times=rock_beats, duration=rock_beats[-1] + 0.5
        )
        assert r_map["base_meter"] == 4
        r_db_indices = [i for i, b in enumerate(r_grid) if int(b["measure"]) > 0]
        assert r_db_indices[:6] == [0, 4, 8, 12, 16, 20]

    def test_single_odd_bars_and_final_three_bar_lock(self) -> None:
        """Viterbi must detect a single 2/4 or 5/4 bar inside 4/4 while locking the final 3 bars."""
        # 4 bars of 4/4 (16 beats) + 1 bar of 2/4 (2 beats) + 5 bars of 4/4 (20 beats) = 38 beats.
        true_dbs_24 = {0, 4, 8, 12, 16, 18, 22, 26, 30, 34}
        probs_24 = np.array(
            [0.90 if i in true_dbs_24 else 0.10 for i in range(38)], dtype=np.float64
        )
        states_24, _ = decode_bar_viterbi(probs_24, base_meter=4, lock_final_bars=3)
        decoded_dbs_24 = [i for i, s in enumerate(states_24) if s == 0]
        assert decoded_dbs_24 == sorted(true_dbs_24)

        # 4 bars of 4/4 (16 beats) + 1 bar of 5/4 (5 beats) + 5 bars of 4/4 (20 beats) = 41 beats.
        true_dbs_54 = {0, 4, 8, 12, 16, 21, 25, 29, 33, 37}
        probs_54 = np.array(
            [0.90 if i in true_dbs_54 else 0.10 for i in range(41)], dtype=np.float64
        )
        states_54, _ = decode_bar_viterbi(probs_54, base_meter=4, lock_final_bars=3)
        decoded_dbs_54 = [i for i, s in enumerate(states_54) if s == 0]
        assert decoded_dbs_54 == sorted(true_dbs_54)

        # Fade-out perturbation inside the final 2 bars must NOT emit a fake odd bar
        # because the final 3 bars (beats 20..31) are locked to base_meter=4.
        fade_probs = np.array(
            [0.90 if i % 4 == 0 else 0.10 for i in range(32)], dtype=np.float64
        )
        fade_probs[26] = 0.95
        fade_probs[30] = 0.95
        fade_probs[24] = 0.05
        fade_probs[28] = 0.05
        states_fade, _ = decode_bar_viterbi(fade_probs, base_meter=4, lock_final_bars=3)
        fade_dbs = [i for i, s in enumerate(states_fade) if s == 0]
        assert fade_dbs == [0, 4, 8, 12, 16, 20, 24, 28]

    def test_half_time_double_time_and_dropout_repair(self) -> None:
        """Beat repair must unify 0.5x/2x stretches and fill 3-beat dropouts while keeping gradual tempo."""
        # Normal 120 BPM (0.5s):
        # - beats 0..7 normal (0.0 .. 3.5)
        # - half-time stretch from 3.5 to 7.5 (missing 4.0, 5.0, 6.0, 7.0)
        # - 3-beat dropout from 7.5 to 9.5 (gap = 2.0s = 4 beats -> 3 missing beats at 8.0, 8.5, 9.0)
        # - double-time extra subdivisions at 9.75 and 10.25 between 9.5, 10.0, 10.5
        # - normal beats 11.0 .. 14.0
        raw = [
            0.0,
            0.5,
            1.0,
            1.5,
            2.0,
            2.5,
            3.0,
            3.5,
            4.5,
            5.5,
            6.5,
            7.5,
            9.5,
            9.75,
            10.0,
            10.25,
            10.5,
            11.0,
            11.5,
            12.0,
            12.5,
            13.0,
            13.5,
            14.0,
        ]
        repaired = repair_beat_times(raw)
        expected = [round(i * 0.5, 4) for i in range(29)]
        assert len(repaired) == len(expected)
        assert max(abs(a - b) for a, b in zip(repaired, expected)) < 1e-3

        # Gradual accelerando (0.60s -> 0.45s over 16 beats) must stay untouched.
        gradual_ibis = np.linspace(0.60, 0.45, 16)
        gradual = [0.0]
        for step in gradual_ibis:
            gradual.append(round(gradual[-1] + float(step), 4))
        assert repair_beat_times(gradual) == gradual

    def test_musicxml_emits_time_signatures_and_divisions(
        self,
    ) -> None:
        """MusicXML emits per-measure time/divisions for odd-meter grids."""
        # 3/4 waltz beat grid (4 measures = 12 beats)
        beats_34: list[dict[str, float | int]] = []
        measure = 1
        for i in range(12):
            if i % 3 == 0:
                beats_34.append({"time": round(i * 0.5, 4), "measure": measure})
                measure += 1
            else:
                beats_34.append({"time": round(i * 0.5, 4), "measure": -1})

        notes = [
            {"t": 0.137, "d": 0.25, "string": 2, "fret": 5, "midi": 55},
            {"t": 1.623, "d": 0.30, "string": 3, "fret": 7, "midi": 62},
        ]
        meter_map = {
            "base_meter": 3,
            "time_signature_events": [
                {
                    "time": 0.0,
                    "measure": 1,
                    "numerator": 3,
                    "denominator": 4,
                    "code": "TS:3/4",
                }
            ],
        }

        mxml = export_musicxml(notes, beats_34, meter_map=meter_map)
        m_root = ET.fromstring(mxml)
        measures = m_root.findall("part/measure")
        assert len(measures) >= 4
        assert measures[0].findtext("attributes/time/beats") == "3"
        assert measures[0].findtext("attributes/time/beat-type") == "4"
        # Every 3/4 measure must sum to 4 * 3 = 12 divisions (excluding <chord/> tones).
        for m_el in measures:
            dur_sum = sum(
                int(n_el.findtext("duration", "0"))
                for n_el in m_el.findall("note")
                if n_el.find("chord") is None
            )
            assert dur_sum == 12


def test_confirmed_compound_bars_keep_pickup_notes_and_curve_through_export() -> None:
    origin = 3.2715
    raw = [origin + 0.3 * i for i in range(32)]
    bars = raw[2::6]
    notes = [
        dict(
            t=3.4512,
            d=0.687,
            string=2,
            fret=7,
            midi=57,
            techniques=["bend"],
            bend_points=[
                dict(t=3.4512, v=0),
                dict(t=3.6812, v=1),
                dict(t=4.1382, v=0),
            ],
        )
    ]
    saved = copy.deepcopy(notes)
    beats, meter = track_beats_and_meter(
        np.zeros(1),
        22050,
        origin=origin,
        duration=45,
        raw_beat_times=raw,
        notes=notes,
        lock_pulse=True,
        locked_downbeats=bars,
        locked_beat_unit=8,
    )
    assert meter["bars_locked"] and meter["pulse_locked"]
    assert meter["estimated_bpm"] == 100
    assert meter["downbeat_scores"] == [0.25] * len(raw)
    assert [b["time"] for b in beats if b["measure"] > 0] == pytest.approx(bars)
    assert [b["time"] for b in beats] == pytest.approx(raw)
    assert meter["time_signature_events"][0]["code"] == "TS:6/8"
    mxml = ET.fromstring(export_musicxml(notes, beats, meter_map=meter))
    assert any(
        t.findtext("beats") == "6" and t.findtext("beat-type") == "8"
        for t in mxml.findall("part/measure/attributes/time")
    )
    assert notes == saved


@pytest.mark.parametrize("length", [7, 9, 12])
def test_confirmed_long_bars_keep_partial_tail(length: int) -> None:
    raw = [0.25 * i for i in range(2 * length + 5)]
    beats, meter = track_beats_and_meter(
        np.zeros(1),
        22050,
        raw_beat_times=raw,
        lock_pulse=True,
        locked_downbeats=raw[2::length],
        locked_beat_unit=8,
    )
    assert meter["base_meter"] == length
    assert [event["code"] for event in meter["time_signature_events"]] == [
        f"TS:{length}/8"
    ]
    assert [b["time"] for b in beats if b["measure"] > 0] == raw[2::length]
    xml = ET.fromstring(export_musicxml([], beats, meter_map=meter))
    assert [
        (t.findtext("beats"), t.findtext("beat-type")) for t in xml.findall(".//time")
    ] == [("2", "8"), (str(length), "8")]


def test_confirmation_requires_valid_complete_bars_on_the_grid() -> None:
    raw = [i * 0.5 for i in range(17)]
    for bars in ([0.1, 2, 4, 6], [0, 2, 2, 4], [0, 4, 6], [0, 2], []):
        with pytest.raises(ValueError, match="Locked downbeats"):
            track_beats_and_meter(
                np.zeros(1),
                22050,
                raw_beat_times=raw,
                lock_pulse=True,
                locked_downbeats=bars,
            )
    with pytest.raises(ValueError, match="locked pulse"):
        track_beats_and_meter(
            np.zeros(1), 22050, raw_beat_times=raw, locked_downbeats=raw[::4]
        )
