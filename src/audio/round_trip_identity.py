"""Verify decoded audio against the pre-encode waveform on its original clock."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import zip_longest
from pathlib import Path

import numpy as np
import soundfile as sf

from src.audio.admission import bounded_blocks


@dataclass(frozen=True)
class AudioRoundTripIdentity:
    """Evidence for the same waveform content on the same channel and clock."""

    sample_rate: int
    channels: int
    source_frames: int
    decoded_frames: int
    compared_audible_blocks: int
    lowest_correlation: float


def verify_audio_round_trip(source: Path, decoded: Path) -> AudioRoundTripIdentity:
    """Require aligned decoded content through the full recording.

    Both paths use the encoder's planned sample rate and channel layout.
    Up to 20 ms of silent end padding is allowed. The check tolerates small
    lossy changes and level differences, with no per-block clock realignment.
    """
    quiet_rms = 0.0002
    minimum_correlation = 0.98
    with sf.SoundFile(source) as left, sf.SoundFile(decoded) as right:
        if (left.samplerate, left.channels) != (right.samplerate, right.channels):
            raise ValueError("Decoded sample rate or channel layout differs")
        if abs(left.frames - right.frames) > left.samplerate // 50:
            raise ValueError("Decoded duration differs by more than 20 ms")
        blocks = 0
        lowest = 1.0
        energies = np.zeros((3, left.channels), dtype=np.float64)
        for source_block, decoded_block in zip_longest(
            bounded_blocks(left), bounded_blocks(right)
        ):
            if source_block is None or decoded_block is None:
                extra = decoded_block if source_block is None else source_block
                if np.max(np.abs(extra)) >= quiet_rms:
                    raise ValueError("Audio differs at the end of the recording")
                continue
            count = min(len(source_block), len(decoded_block))
            if any(
                np.any(np.abs(block[count:]) >= quiet_rms)
                for block in (source_block, decoded_block)
            ):
                raise ValueError("Audio differs at the end of the recording")
            a, b = (
                source_block[:count].astype(np.float64),
                decoded_block[:count].astype(np.float64),
            )
            power_a, power_b, cross = block_stats = np.stack(
                (np.sum(a * a, axis=0), np.sum(b * b, axis=0), np.sum(a * b, axis=0))
            )
            energies += block_stats
            rms_a = np.sqrt(power_a / count)
            rms_b = np.sqrt(power_b / count)
            audible = np.maximum(rms_a, rms_b) >= quiet_rms
            if np.any(audible & (np.minimum(rms_a, rms_b) < quiet_rms / 2)):
                raise ValueError("Decoded audio changes audible or silent channels")
            if np.any(audible):
                corr = cross[audible] / np.sqrt(power_a[audible] * power_b[audible])
                lowest = min(lowest, float(corr.min()))
                if lowest < minimum_correlation:
                    raise ValueError(
                        "Decoded waveform differs at the original sample clock"
                    )
                blocks += 1
        if not blocks:
            raise ValueError("Silent audio cannot establish song identity")
        power_a, power_b, cross = energies
        voiced = power_a >= quiet_rms**2 * min(left.frames, right.frames)
        if np.any(voiced):
            whole = cross[voiced] / np.sqrt(power_a[voiced] * power_b[voiced])
            lowest = min(lowest, float(whole.min()))
            if lowest < minimum_correlation:
                raise ValueError(
                    "Decoded waveform dynamics differ across the recording"
                )
        return AudioRoundTripIdentity(
            left.samplerate, left.channels, left.frames, right.frames, blocks, lowest
        )
