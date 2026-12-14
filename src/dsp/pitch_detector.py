"""Pitch detection engine using the YIN autocorrelation algorithm."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class PitchFrame:
    """Structure representing pitch detection results for an audio frame.

    Attributes:
        f0_hz: Fundamental frequency in Hz (0.0 if unvoiced/silent).
        midi_note: Closest MIDI pitch number (e.g. 40 for E2, 69 for A4).
        cents_offset: Detuning relative to exact MIDI pitch (-50.0 to +50.0).
        confidence: Detection confidence score (0.0 to 1.0).
        is_voiced: Boolean indicating whether valid pitch was detected.
        note_name: Standard musical note name (e.g. "E2", "A4").
    """

    f0_hz: float
    midi_note: int
    cents_offset: float
    confidence: float
    is_voiced: bool
    note_name: str


NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


class YinPitchDetector:
    """YIN pitch detection engine for real-time fundamental frequency tracking.

    Supports pitch tracking across standard guitar range (E2 ~82.41 Hz to E6 ~1318.51 Hz).
    """

    def __init__(
        self,
        sample_rate: int = 44100,
        threshold: float = 0.15,
        min_freq: float = 80.0,
        max_freq: float = 1400.0,
        energy_threshold: float = 1e-4,
    ) -> None:
        """Initialize YinPitchDetector.

        Args:
            sample_rate: Audio sampling frequency in Hz.
            threshold: YIN absolute threshold for dip detection.
            min_freq: Minimum frequency in Hz (default 80.0 Hz for E2).
            max_freq: Maximum frequency in Hz (default 1400.0 Hz for E6).
            energy_threshold: Minimum RMS energy threshold for voiced detection.
        """
        self.sample_rate: int = sample_rate
        self.threshold: float = threshold
        self.min_freq: float = min_freq
        self.max_freq: float = max_freq
        self.energy_threshold: float = energy_threshold

        self.tau_min: int = max(2, int(self.sample_rate / self.max_freq))
        self.tau_max: int = int(self.sample_rate / self.min_freq)

    def detect_pitch(self, audio_frame: np.ndarray) -> PitchFrame:
        """Compute fundamental frequency (f0) and MIDI pitch for an audio frame.

        Args:
            audio_frame: 1D numpy array of floating-point PCM audio samples.

        Returns:
            PitchFrame containing pitch, midi_note, cents, and confidence.
        """
        if audio_frame.ndim != 1:
            raise ValueError(
                f"Input audio_frame must be a 1D array, got shape {audio_frame.shape}"
            )

        if len(audio_frame) < self.tau_max * 2:
            raise ValueError(
                f"Audio frame length ({len(audio_frame)}) must be at least "
                f"2 * tau_max ({self.tau_max * 2} samples) for min_freq {self.min_freq} Hz."
            )

        signal = audio_frame.astype(np.float64)
        rms = float(np.sqrt(np.mean(signal**2)))
        if rms < self.energy_threshold:
            return PitchFrame(
                f0_hz=0.0,
                midi_note=0,
                cents_offset=0.0,
                confidence=0.0,
                is_voiced=False,
                note_name="N/A",
            )

        d = self._difference_function(signal)
        cmndf = self._cumulative_mean_normalized_difference(d)

        tau = self._absolute_threshold(cmndf)
        if tau == 0:
            return PitchFrame(
                f0_hz=0.0,
                midi_note=0,
                cents_offset=0.0,
                confidence=0.0,
                is_voiced=False,
                note_name="N/A",
            )

        refined_tau = self._parabolic_interpolation(cmndf, tau)
        f0 = self.sample_rate / refined_tau
        cmndf_val = cmndf[tau]
        confidence = float(np.clip(1.0 - cmndf_val, 0.0, 1.0))

        if f0 < self.min_freq or f0 > self.max_freq or confidence < 0.2:
            return PitchFrame(
                f0_hz=0.0,
                midi_note=0,
                cents_offset=0.0,
                confidence=confidence,
                is_voiced=False,
                note_name="N/A",
            )

        midi_exact = 69.0 + 12.0 * np.log2(f0 / 440.0)
        midi_note = int(np.round(midi_exact))
        cents_offset = float((midi_exact - midi_note) * 100.0)
        note_name = self.midi_to_note_name(midi_note)

        return PitchFrame(
            f0_hz=float(f0),
            midi_note=midi_note,
            cents_offset=cents_offset,
            confidence=confidence,
            is_voiced=True,
            note_name=note_name,
        )

    def _difference_function(self, x: np.ndarray) -> np.ndarray:
        """Step 1: Compute square difference function d(tau)."""
        w = len(x) // 2
        d = np.zeros(self.tau_max + 1, dtype=np.float64)
        x_w = x[:w]
        for tau in range(1, self.tau_max + 1):
            diff = x_w - x[tau : tau + w]
            d[tau] = np.dot(diff, diff)
        return d

    def _cumulative_mean_normalized_difference(self, d: np.ndarray) -> np.ndarray:
        """Step 2 & 3: Compute Cumulative Mean Normalized Difference Function."""
        cmndf = np.zeros_like(d)
        cmndf[0] = 1.0
        running_sum = 0.0

        for tau in range(1, len(d)):
            running_sum += d[tau]
            if running_sum > 0.0:
                cmndf[tau] = d[tau] / (running_sum / tau)
            else:
                cmndf[tau] = 1.0
        return cmndf

    def _absolute_threshold(self, cmndf: np.ndarray) -> int:
        """Step 4: Find first local minimum below absolute threshold."""
        for tau in range(self.tau_min, self.tau_max):
            if cmndf[tau] < self.threshold:
                while tau + 1 < self.tau_max and cmndf[tau + 1] < cmndf[tau]:
                    tau += 1
                return tau

        min_tau = self.tau_min
        min_val = cmndf[self.tau_min]
        for tau in range(self.tau_min, self.tau_max):
            if cmndf[tau] < min_val:
                min_val = cmndf[tau]
                min_tau = tau
        return min_tau if min_val < 0.8 else 0

    def _parabolic_interpolation(self, cmndf: np.ndarray, tau: int) -> float:
        """Step 5: Refine tau via parabolic interpolation."""
        if tau <= 1 or tau >= len(cmndf) - 1:
            return float(tau)

        s0 = cmndf[tau - 1]
        s1 = cmndf[tau]
        s2 = cmndf[tau + 1]

        denom = s0 - 2.0 * s1 + s2
        if abs(denom) < 1e-9:
            return float(tau)

        delta = (s0 - s2) / (2.0 * denom)
        return float(tau + delta)

    @staticmethod
    def midi_to_note_name(midi_note: int) -> str:
        """Convert a MIDI pitch integer into standard note name string.

        Args:
            midi_note: MIDI note number (e.g., 69 for A4).

        Returns:
            Note name string (e.g., "A4", "E2").
        """
        note_idx = midi_note % 12
        octave = (midi_note // 12) - 1
        return f"{NOTE_NAMES[note_idx]}{octave}"
