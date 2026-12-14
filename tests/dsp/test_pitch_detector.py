from __future__ import annotations

import time

import numpy as np
import pytest

from src.dsp.pitch_detector import PitchFrame, YinPitchDetector


class TestYinPitchDetector:
    """Test suite for YIN pitch detection engine."""

    def test_detector_default_initialization(self) -> None:
        """Test default parameter initialization."""
        detector = YinPitchDetector()
        assert detector.sample_rate == 44100
        assert detector.threshold == 0.15
        assert detector.min_freq == 80.0
        assert detector.max_freq == 1400.0
        assert detector.energy_threshold == 1e-4

    def test_detector_custom_initialization(self) -> None:
        """Test custom parameter initialization."""
        detector = YinPitchDetector(
            sample_rate=48000,
            threshold=0.1,
            min_freq=70.0,
            max_freq=1000.0,
            energy_threshold=1e-3,
        )
        assert detector.sample_rate == 48000
        assert detector.threshold == 0.1
        assert detector.min_freq == 70.0
        assert detector.max_freq == 1000.0
        assert detector.energy_threshold == 1e-3

    def test_unvoiced_frame_on_silence(self) -> None:
        """Test that silent audio frames return unvoiced PitchFrame."""
        detector = YinPitchDetector(sample_rate=44100)
        silent_frame = np.zeros(2048, dtype=np.float32)

        res = detector.detect_pitch(silent_frame)
        assert isinstance(res, PitchFrame)
        assert res.is_voiced is False
        assert res.f0_hz == 0.0
        assert res.midi_note == 0
        assert res.note_name == "N/A"

    @pytest.mark.parametrize(
        "freq_hz, expected_midi, expected_note",
        [
            (82.41, 40, "E2"),  # Low E string
            (110.0, 45, "A2"),  # A string
            (220.0, 57, "A3"),  # Octave above A2
            (440.0, 69, "A4"),  # Concert A
            (329.63, 64, "E4"),  # High E string
        ],
    )
    def test_sine_wave_pitch_tracking(
        self, freq_hz: float, expected_midi: int, expected_note: str
    ) -> None:
        """Test pitch detection on pure sine wave signals across guitar frequencies."""
        sample_rate = 44100
        detector = YinPitchDetector(sample_rate=sample_rate)

        duration = 0.05  # 50 ms frame
        t = np.linspace(0.0, duration, int(sample_rate * duration), endpoint=False)
        audio_frame = (0.5 * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)

        res = detector.detect_pitch(audio_frame)

        assert res.is_voiced is True
        assert abs(res.f0_hz - freq_hz) < 2.0  # within 2 Hz accuracy
        assert res.midi_note == expected_midi
        assert res.note_name == expected_note
        assert res.confidence > 0.7

    def test_midi_to_note_name_conversion(self) -> None:
        """Test MIDI pitch integer to note name formatting."""
        assert YinPitchDetector.midi_to_note_name(40) == "E2"
        assert YinPitchDetector.midi_to_note_name(60) == "C4"
        assert YinPitchDetector.midi_to_note_name(69) == "A4"
        assert YinPitchDetector.midi_to_note_name(88) == "E6"

    def test_latency_performance_under_budget(self) -> None:
        """Test that YIN frame detection completes within reasonable CPU budget."""
        detector = YinPitchDetector(sample_rate=44100)
        t = np.linspace(0.0, 0.05, int(44100 * 0.05), endpoint=False)
        audio_frame = 0.5 * np.sin(2.0 * np.pi * 440.0 * t)

        start = time.perf_counter()
        _ = detector.detect_pitch(audio_frame)
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        # Ensure execution completes within generous boundary for CI runners
        assert elapsed_ms < 500.0

    def test_short_frame_raises_value_error(self) -> None:
        """Test that detect_pitch raises ValueError when frame length is insufficient."""
        detector = YinPitchDetector(sample_rate=44100)
        short_frame = np.zeros(100, dtype=np.float32)
        with pytest.raises(ValueError, match="Audio frame length"):
            detector.detect_pitch(short_frame)

    def test_detect_pitch_2d_input_raises_value_error(self) -> None:
        """Test that detect_pitch raises ValueError when passed a 2D audio frame."""
        detector = YinPitchDetector(sample_rate=44100)
        invalid_2d_frame = np.zeros((1000, 2), dtype=np.float32)
        with pytest.raises(ValueError, match="Input audio_frame must be a 1D array"):
            detector.detect_pitch(invalid_2d_frame)
