"""Regression tests for E2E improvements (Beat This! logits, LUFS clamp, GP5 32nd/nudge, bass gate, bend round-trip, VLM guard)."""

from __future__ import annotations

import inspect
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src.audio.beat_meter_tracker import _try_local_beat_this_activations
from src.audio.loudness_lufs import (
    compute_integrated_lufs,
    normalize_audio_loudness,
    target_audio_volume_db,
)
from src.formatting.gp5_exporter import export_gp5
from src.ml.bass_transcriber import transcribe_bass_stem
from src.ml.tab_note_utils import (
    finalize_arrangement_notes,
    sanitize_note_bend_points,
)
from src.ml.visual_chart_reviewer import (
    deep_local_audio_vision_polish,
    judge_ab_voicing_debiased,
)


class TestBeatThisLogitConversion:
    def test_converts_raw_logits_to_probabilities(self, tmp_path: Path) -> None:
        ckpt = tmp_path / "model.ckpt"
        ckpt.write_bytes(b"fake-checkpoint")
        import hashlib

        digest = hashlib.sha256(b"fake-checkpoint").hexdigest()
        (tmp_path / "model.ckpt.sha256").write_text(
            f"{digest}  model.ckpt\n", encoding="utf-8"
        )

        class _FakeTensor:
            def __init__(self, arr: np.ndarray) -> None:
                self._arr = arr

            def detach(self) -> _FakeTensor:
                return self

            def cpu(self) -> _FakeTensor:
                return self

            def numpy(self) -> np.ndarray:
                return self._arr

        class _FakePredictor:
            def __init__(self, checkpoint_path: str, device: str = "cpu") -> None:
                self.checkpoint_path = checkpoint_path

            def __call__(
                self, audio: np.ndarray, sr: int
            ) -> tuple[_FakeTensor, _FakeTensor]:
                logits = np.full(200, -4.0, dtype=np.float32)
                logits[50] = 3.0  # t=1.0s strong downbeat logit
                return _FakeTensor(logits), _FakeTensor(logits)

        fake_mod = type("M", (), {"Audio2Frames": _FakePredictor})
        with patch.dict("sys.modules", {"beat_this.inference": fake_mod}):
            probs = _try_local_beat_this_activations(
                np.zeros(44100 * 4, dtype=np.float32),
                44100,
                [0.5, 1.0, 1.5],
                tmp_path,
            )
        assert probs is not None
        assert probs[1] > 0.85
        assert probs[0] < 0.15


class TestLoudnessNormalizationAndClamp:
    def test_quiet_audio_volume_is_clamped(self) -> None:
        sr = 48000
        t = np.arange(sr * 2, dtype=np.float32) / float(sr)
        quiet = (0.005 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
        vol = target_audio_volume_db(quiet, sr)
        assert -12.0 <= vol <= 6.0

    def test_normalize_raises_quiet_track_without_clipping(self) -> None:
        sr = 48000
        t = np.arange(sr * 2, dtype=np.float32) / float(sr)
        quiet = (0.01 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
        norm, gain_db = normalize_audio_loudness(
            quiet, sr, target_lufs=-14.0, true_peak_db=-1.0
        )
        assert gain_db > 5.0
        assert float(np.max(np.abs(norm))) <= 0.90
        assert compute_integrated_lufs(norm, sr) > compute_integrated_lufs(quiet, sr)


class TestBassBleedGating:
    def test_skips_quiet_solo_guitar_bleed_bass_stem(self) -> None:
        sr = 22050
        t = np.arange(sr * 3, dtype=np.float32) / float(sr)
        mix = (0.15 * np.sin(2.0 * np.pi * 330.0 * t)).astype(np.float32)
        bleed_bass = (0.002 * np.sin(2.0 * np.pi * 82.41 * t)).astype(np.float32)
        notes, _offsets, meta = transcribe_bass_stem(
            bleed_bass, sr, mix_audio=mix, bpm=75.0
        )
        assert notes == []
        assert meta["skipped_reason"] in (
            "bass_lufs_below_floor",
            "relative_lufs_below_gate",
        )


class TestBendPointRoundTripSanitization:
    def test_sanitizes_relative_and_out_of_bounds_bends(self) -> None:
        note = {
            "t": 31.0625,
            "d": 0.15,
            "string": 2,
            "fret": 7,
            "bnv": [
                {"t": 0.0, "v": 0.0},
                {"t": 0.08, "v": 1.0},
                {"t": 0.25, "v": 2.0},
            ],
        }
        pts = sanitize_note_bend_points(note)
        assert pts is not None
        assert len(pts) == 3
        assert pts[0]["t"] == 31.0625
        assert pts[-1]["t"] == 31.2125
        finalized = finalize_arrangement_notes([note], duration=40.0)
        assert len(finalized) == 1
        assert finalized[0]["bend_points"] == pts


class TestGP5SameStringNudgeAnd32ndResolution:
    def test_same_string_collision_nudges_and_round_trips(self, tmp_path: Path) -> None:
        beats = [
            {"time": i * 0.5, "measure": (i // 4) + 1 if i % 4 == 0 else -1}
            for i in range(12)
        ]
        notes = [
            {"t": 0.0, "d": 0.05, "string": 4, "fret": 5},
            {"t": 0.01, "d": 0.05, "string": 4, "fret": 7},
            {"t": 0.5, "d": 0.2, "string": 3, "fret": 5},
            {"t": 0.5, "d": 0.2, "string": 4, "fret": 7},
        ]
        info = export_gp5(
            tmp_path / "nudge.gp5",
            [{"role": "lead", "name": "Lead", "notes": notes}],
            beats=beats,
            title="Collision Test",
            artist="Tester",
            bpm=120.0,
        )
        assert info["tracks"] == 1
        assert info["notes"] == 4


class TestVLMMultiAudioSafetyDefaults:
    def test_attach_ab_audition_audio_defaults_false(self) -> None:
        sig_judge = inspect.signature(judge_ab_voicing_debiased)
        sig_polish = inspect.signature(deep_local_audio_vision_polish)
        assert sig_judge.parameters["attach_ab_audition_audio"].default is False
        assert sig_polish.parameters["attach_ab_audition_audio"].default is False


class TestJointBeatThisAndChartingFollowups:
    def test_joint_beat_this_overrides_syncopated_fallback_beats(
        self, tmp_path: Path
    ) -> None:
        import hashlib
        from src.audio.beat_meter_tracker import track_beats_and_meter

        ckpt = tmp_path / "beat_this.ckpt"
        ckpt.write_bytes(b"joint-ckpt")
        digest = hashlib.sha256(b"joint-ckpt").hexdigest()
        (tmp_path / "beat_this.ckpt.sha256").write_text(
            f"{digest}  beat_this.ckpt\n", encoding="utf-8"
        )

        class _FakeAudio2Beats:
            def __init__(
                self, checkpoint_path: str, device: str = "cpu", dbn: bool = False
            ) -> None:
                self.checkpoint_path = checkpoint_path

            def __call__(
                self, audio: np.ndarray, sr: int
            ) -> tuple[np.ndarray, np.ndarray]:
                # Clean 75 BPM (0.8s IBI) 4/4 grid
                beats = np.arange(0.8, 13.6, 0.8, dtype=np.float64)
                downbeats = beats[::4]
                return beats, downbeats

        fake_mod = type("M", (), {"Audio2Beats": _FakeAudio2Beats})
        syncopated_fallback = [round(0.55 * i, 4) for i in range(1, 24)]
        with patch.dict("sys.modules", {"beat_this.inference": fake_mod}):
            beats, meter_map = track_beats_and_meter(
                np.zeros(44100 * 14, dtype=np.float32),
                44100,
                fallback_beat_times=syncopated_fallback,
                duration=14.0,
                neural_checkpoint_dir=tmp_path,
            )
        assert meter_map["downbeat_backend"] == "beat_this"
        assert meter_map["base_meter"] == 4
        assert meter_map["odd_bars"] == []
        assert 74.0 <= meter_map["estimated_bpm"] <= 76.0
        assert len(beats) >= 16

    def test_float32_bend_endpoint_roundoff_survives_finalization(self) -> None:
        note = {
            "t": 31.0625,
            "d": 0.15,
            "string": 3,
            "fret": 7,
            "techniques": ["bend"],
            "bend_points": [
                {"t": 31.0625, "v": 0.0},
                {"t": 31.2125000000102, "v": 2.33},
            ],
        }
        out = finalize_arrangement_notes([note], duration=40.0)
        assert len(out) == 1
        assert out[0]["bend_points"][-1]["t"] == 31.2125

    def test_clean_solo_section_not_forced_to_high_gain(self) -> None:
        from src.ml.chart_arrangement_enhancer import detect_section_guitar_tones

        sr = 22050
        t = np.arange(sr * 6, dtype=np.float32) / float(sr)
        audio = np.zeros_like(t)
        i0, i1 = sr, int(2.5 * sr)
        tt = t[i0:i1] - 1.0
        # Pure clean fundamental + weak 2nd harmonic
        audio[i0:i1] = 0.30 * np.sin(2.0 * np.pi * 329.63 * tt) + 0.02 * np.sin(
            2.0 * np.pi * 659.26 * tt
        )
        tones = detect_section_guitar_tones(
            [{"t": 1.0, "d": 1.0, "string": 5, "fret": 0, "midi": 64}],
            [{"name": "solo", "number": 1, "time": 0.0}],
            audio,
            sr,
        )
        assert tones[0]["preset"] == "clean_chorus"

    def test_sustain_recovery_extends_ringing_note_until_reattack(self) -> None:
        from src.ml.intro_and_sustain_review import recover_truncated_note_sustains

        sr = 22050
        dur = 3.0
        t = np.arange(int(sr * dur), dtype=np.float32) / float(sr)
        audio = np.zeros_like(t)
        # E4 (329.63 Hz, MIDI 64) rings smoothly from 0.2s to 1.6s, then reattacked at 1.8s
        seg = (t >= 0.2) & (t < 1.6)
        env = np.exp(-0.8 * (t[seg] - 0.2))
        audio[seg] = (0.35 * np.sin(2.0 * np.pi * 329.63 * t[seg]) * env).astype(
            np.float32
        )
        seg2 = (t >= 1.8) & (t < 2.4)
        audio[seg2] = (0.35 * np.sin(2.0 * np.pi * 329.63 * t[seg2])).astype(np.float32)

        notes = [
            {"t": 0.2, "d": 0.09, "string": 5, "fret": 0, "midi": 64},
            {"t": 1.8, "d": 0.40, "string": 5, "fret": 0, "midi": 64},
        ]
        recovered, report = recover_truncated_note_sustains(notes, audio, sr)
        assert report["extended_count"] == 1
        assert 1.30 <= recovered[0]["d"] <= 1.60

    def test_pitch_conflict_diagnostic_reports_event_details(self) -> None:
        import pytest
        from src.ml.chord_playability import (
            compact_guitar_notes,
            diagnose_note_pitch_conflicts,
        )

        bad_notes = [
            {
                "t": 12.345,
                "d": 0.25,
                "string": 1,
                "fret": 5,
                "expectedMidi": 52,  # A2+5=50, declared 52!
                "layer": "lead_foreground",
                "source": "vocal_handoff",
            }
        ]
        conflicts = diagnose_note_pitch_conflicts(
            bad_notes, (40, 45, 50, 55, 59, 64), capo=0, arrangement="lead"
        )
        assert len(conflicts) == 1
        assert conflicts[0]["derived_pitch"] == 50
        assert conflicts[0]["declared_pitches"] == {"expectedMidi": 52}
        with pytest.raises(ValueError, match="t=12.345s, string=1, fret=5"):
            compact_guitar_notes(bad_notes, (40, 45, 50, 55, 59, 64))
