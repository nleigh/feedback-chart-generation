"""Per-note stereo acoustic feature cache and semitone-bleed verification."""

from __future__ import annotations

import bisect
from collections import OrderedDict
import hashlib
import math
from typing import Any

import numpy as np

from src.ml.guitar_acoustics import (
    STANDARD_OPEN_MIDI,
    _as_channels_first,
    _power_rfft_spectrum,
    _stereo_rms_db,
    _stereo_spatial_profile,
    estimate_note_inharmonicity,
)


def valid_guitar_positions(
    midi_pitch: int,
    open_midi: list[int] | tuple[int, ...] = STANDARD_OPEN_MIDI,
    max_fret: int = 22,
) -> list[tuple[int, int]]:
    """Return all valid ``(string_idx_0_to_5, fret)`` pairs for a MIDI pitch."""
    positions: list[tuple[int, int]] = []
    for string_idx, open_pitch in enumerate(open_midi):
        fret = int(midi_pitch) - int(open_pitch)
        if 0 <= fret <= max_fret:
            positions.append((string_idx, fret))
    return positions


def _note_time(note: dict[str, Any]) -> float:
    if "t" in note:
        return float(note["t"])
    return float(note["time"])


def _note_dur(note: dict[str, Any]) -> float:
    if "dur" in note:
        return float(note["dur"])
    if "d" in note:
        return float(note["d"])
    return float(note.get("duration", 0.1))


def _set_time_dur_sf(
    note: dict[str, Any],
    time_sec: float,
    dur_sec: float,
    string_idx: int,
    fret: int,
) -> dict[str, Any]:
    updated = dict(note)
    if "t" in updated or "time" not in updated:
        updated["t"] = round(time_sec, 4)
    if "time" in updated:
        updated["time"] = round(time_sec, 4)
    if "dur" in updated:
        updated["dur"] = round(dur_sec, 4)
    elif "d" in updated:
        updated["d"] = round(dur_sec, 4)
    elif "duration" in updated:
        updated["duration"] = round(dur_sec, 4)
    else:
        updated["dur"] = round(dur_sec, 4)
    if "s" in updated:
        updated["s"] = int(string_idx)
    if "string" in updated or "s" not in updated:
        updated["string"] = int(string_idx)
    if "f" in updated:
        updated["f"] = int(fret)
    if "fret" in updated or "f" not in updated:
        updated["fret"] = int(fret)
    return updated


def _note_string(note: dict[str, Any]) -> int:
    if "s" in note:
        return int(note["s"])
    return int(note["string"])


def _note_fret(note: dict[str, Any]) -> int:
    if "f" in note:
        return int(note["f"])
    return int(note["fret"])


def _note_pitch(
    note: dict[str, Any],
    open_midi: list[int] | tuple[int, ...] = STANDARD_OPEN_MIDI,
) -> int:
    for key in ("midi", "pitch", "detected", "expectedMidi"):
        if key in note and note[key] is not None:
            return int(round(float(note[key])))
    return int(open_midi[_note_string(note)]) + _note_fret(note)


def _is_corroborated_event(
    t: float,
    pitch: int,
    corroborated_events: list[tuple[float, int]] | None,
    *,
    tol_sec: float = 0.060,
) -> bool:
    if not corroborated_events:
        return False
    return any(abs(t - ct) <= tol_sec and pitch == cp for ct, cp in corroborated_events)


_ACOUSTIC_NOTE_CACHE: OrderedDict[
    tuple[bytes, int, tuple[int, ...]],
    dict[tuple[int, int, float, int], dict[str, float]],
] = OrderedDict()
_ACOUSTIC_NOTE_CACHE_MAX_BUFFERS = 4


def _audio_buffer_digest(audio: np.ndarray) -> bytes:
    """Compute a fast collision-resistant digest over up to 8,192 strided samples."""
    flat = np.ascontiguousarray(audio).reshape(-1)
    step = max(1, flat.size // 8192)
    h = hashlib.blake2b(digest_size=16)
    h.update(str(audio.shape).encode("ascii"))
    h.update(str(audio.dtype).encode("ascii"))
    h.update(flat[::step].tobytes())
    if flat.size > 0:
        h.update(flat[-1:].tobytes())
    return h.digest()


def clear_acoustic_note_cache() -> None:
    """Clear the per-audio memoized acoustic note feature cache."""
    _ACOUSTIC_NOTE_CACHE.clear()


def snap_onset_to_local_transient(
    ch_audio: np.ndarray,
    sample_rate: int,
    i0: int,
    *,
    prev_sample: int | None = None,
    next_sample: int | None = None,
    back_sec: float = 0.030,
    forward_sec: float = 0.025,
    step_sec: float = 0.004,
    win_sec: float = 0.016,
    min_rise_db: float = 3.0,
    min_improvement_db: float = 1.5,
) -> int:
    """Re-snap an onset sample index to a sharper local pick transient within bounds.

    Mitigates +/-15..30 ms onset annotation/detector jitter (Stefani et al., 2024)
    so pre-attack RMS windows do not straddle the true pick transient. Leaves flat
    sustains, legato notes, and already-aligned onsets untouched.
    """
    n_samples = ch_audio.shape[1]
    if n_samples == 0 or sample_rate <= 0:
        return i0

    step = max(1, int(round(step_sec * sample_rate)))
    win = max(16, int(round(win_sec * sample_rate)))
    max_start = max(0, n_samples - win)

    lo = max(win, i0 - int(round(back_sec * sample_rate)))
    hi = min(max_start, i0 + int(round(forward_sec * sample_rate)))
    if prev_sample is not None and prev_sample < i0:
        lo = max(lo, (prev_sample + i0) // 2)
    if next_sample is not None and next_sample > i0:
        hi = min(hi, (i0 + next_sample) // 2)
    if lo >= hi:
        return i0

    def _rise_at(pos: int) -> float:
        pre_start = max(0, pos - win)
        post_end = min(n_samples, pos + win)
        if pos <= pre_start or post_end <= pos:
            return 0.0
        pre_db = _stereo_rms_db(ch_audio[:, pre_start:pos])
        post_db = _stereo_rms_db(ch_audio[:, pos:post_end])
        return post_db - pre_db

    base_rise = _rise_at(i0)
    best_pos = i0
    best_rise = base_rise

    pos = lo
    while pos <= hi:
        rise = _rise_at(pos)
        if rise > best_rise:
            best_rise = rise
            best_pos = pos
        pos += step

    if (
        best_pos != i0
        and best_rise >= min_rise_db
        and (best_rise - base_rise) >= min_improvement_db
    ):
        return best_pos
    return i0


def annotate_note_acoustics(
    notes: list[dict[str, Any]],
    audio: np.ndarray,
    sample_rate: int,
    open_midi: list[int] | tuple[int, ...] = STANDARD_OPEN_MIDI,
    *,
    snap_to_transient: bool = True,
) -> list[dict[str, Any]]:
    """Annotate each note with stereo-power H1 (139 ms) and H2 (70 ms) spectral dB."""
    if not notes or audio.size == 0:
        return [dict(n) for n in notes]

    ch_audio = _as_channels_first(audio)
    n_samples = ch_audio.shape[1]
    h1_len = max(512, int(round(0.139 * sample_rate)))
    h2_len = max(256, int(round(0.070 * sample_rate)))
    hann_h1 = np.hanning(h1_len).astype(np.float32)
    hann_h2 = np.hanning(h2_len).astype(np.float32)
    freqs_h1 = np.fft.rfftfreq(h1_len, d=1.0 / float(sample_rate))
    freqs_h2 = np.fft.rfftfreq(h2_len, d=1.0 / float(sample_rate))

    buf_key = (_audio_buffer_digest(ch_audio), int(sample_rate), tuple(ch_audio.shape))
    note_cache = _ACOUSTIC_NOTE_CACHE.get(buf_key)
    if note_cache is None:
        note_cache = {}
        _ACOUSTIC_NOTE_CACHE[buf_key] = note_cache
        while len(_ACOUSTIC_NOTE_CACHE) > _ACOUSTIC_NOTE_CACHE_MAX_BUFFERS:
            _ACOUSTIC_NOTE_CACHE.popitem(last=False)
    else:
        _ACOUSTIC_NOTE_CACHE.move_to_end(buf_key)

    sorted_times = sorted(_note_time(n) for n in notes)

    def _acoustic_obs_dur(t_val: float, raw_dur: float) -> float:
        base = max(raw_dur, 0.095)
        pos = bisect.bisect_right(sorted_times, t_val + 0.025)
        if pos < len(sorted_times):
            return max(raw_dur, min(sorted_times[pos] - t_val, base))
        return base

    def _neighbor_samples(t_val: float) -> tuple[int | None, int | None]:
        prev_pos = bisect.bisect_left(sorted_times, t_val - 0.012) - 1
        next_pos = bisect.bisect_right(sorted_times, t_val + 0.012)
        prev_s = (
            int(round(sorted_times[prev_pos] * sample_rate)) if prev_pos >= 0 else None
        )
        next_s = (
            int(round(sorted_times[next_pos] * sample_rate))
            if next_pos < len(sorted_times)
            else None
        )
        return prev_s, next_s

    annotated: list[dict[str, Any]] = []
    for raw in notes:
        note = dict(raw)
        t = _note_time(note)
        dur = _note_dur(note)
        obs_dur = _acoustic_obs_dur(t, dur)
        pitch = _note_pitch(note, open_midi)
        note["midi"] = pitch

        raw_i0 = max(0, min(max(0, n_samples - h2_len), int(round(t * sample_rate))))
        if snap_to_transient:
            prev_s, next_s = _neighbor_samples(t)
            i0 = min(
                max(0, n_samples - h2_len),
                snap_onset_to_local_transient(
                    ch_audio,
                    sample_rate,
                    raw_i0,
                    prev_sample=prev_s,
                    next_sample=next_s,
                ),
            )
        else:
            i0 = raw_i0

        cache_key = (raw_i0, i0, round(obs_dur, 4), int(pitch))
        cached_feats = note_cache.get(cache_key)
        if cached_feats is not None:
            note.update(cached_feats)
            annotated.append(note)
            continue

        seg_h2 = ch_audio[:, i0 : i0 + h2_len]
        rms_db = _stereo_rms_db(seg_h2)

        pre0 = max(0, i0 - int(0.045 * sample_rate))
        pre1 = max(pre0 + 32, i0 - int(0.005 * sample_rate))
        pre_db = _stereo_rms_db(ch_audio[:, pre0:pre1])
        attack_rise_db = rms_db - pre_db

        win0 = max(0, i0 - int(0.12 * sample_rate))
        win1 = min(n_samples, i0 + int(0.18 * sample_rate))
        win_rms_db = _stereo_rms_db(ch_audio[:, win0:win1])

        seg_h1 = ch_audio[:, i0 : min(n_samples, i0 + h1_len)]
        spec_h1 = _power_rfft_spectrum(seg_h1, hann_h1)
        spec_h2 = _power_rfft_spectrum(seg_h2, hann_h2)

        dur_samples = int(round(obs_dur * sample_rate))
        for hop_ms in (0.018, 0.036):
            shift = int(round(hop_ms * sample_rate))
            if shift < dur_samples and (i0 + shift + h2_len) <= n_samples:
                s_h1 = _power_rfft_spectrum(
                    ch_audio[:, i0 + shift : min(n_samples, i0 + shift + h1_len)],
                    hann_h1,
                )
                s_h2 = _power_rfft_spectrum(
                    ch_audio[:, i0 + shift : i0 + shift + h2_len],
                    hann_h2,
                )
                spec_h1 = np.maximum(spec_h1, s_h1)
                spec_h2 = np.maximum(spec_h2, s_h2)

        f0 = 440.0 * (2.0 ** ((pitch - 69) / 12.0))
        h1_db = _narrowband_peak_db(spec_h1, freqs_h1, f0, half_width_ratio=0.022)
        h2_db = _narrowband_peak_db(spec_h2, freqs_h2, 2.0 * f0, half_width_ratio=0.028)
        h3_db = _narrowband_peak_db(spec_h2, freqs_h2, 3.0 * f0, half_width_ratio=0.028)

        hf_mask = (freqs_h2 >= 2200.0) & (freqs_h2 <= min(5500.0, sample_rate * 0.48))
        hf_val = float(np.mean(spec_h2[hf_mask])) if np.any(hf_mask) else 1e-6
        hf_db = 20.0 * math.log10(hf_val + 1e-12)

        pan_az, coherence = _stereo_spatial_profile(seg_h1)
        inharm_b = estimate_note_inharmonicity(seg_h1, sample_rate, f0)

        feats = {
            "rms_db": round(rms_db, 2),
            "win_rms_db": round(win_rms_db, 2),
            "attack_rise_db": round(attack_rise_db, 2),
            "onset_snap_ms": round((i0 - raw_i0) * 1000.0 / float(sample_rate), 2),
            "h1_db": round(h1_db, 2),
            "h2_db": round(h2_db, 2),
            "h3_db": round(h3_db, 2),
            "h2_minus_h1_db": round(h2_db - h1_db, 2),
            "hf_db": round(hf_db, 2),
            "pan_azimuth": pan_az,
            "stereo_coherence": coherence,
            "inharmonicity_b": inharm_b,
        }
        note_cache[cache_key] = feats
        note.update(feats)
        annotated.append(note)

    return annotated


def _narrowband_peak_db(
    spectrum: np.ndarray,
    freqs: np.ndarray,
    center_hz: float,
    half_width_ratio: float = 0.022,
) -> float:
    low = center_hz * (1.0 - half_width_ratio)
    high = center_hz * (1.0 + half_width_ratio)
    mask = (freqs >= low) & (freqs <= high)
    if not np.any(mask):
        idx = int(np.argmin(np.abs(freqs - center_hz)))
        val = float(spectrum[idx])
    else:
        val = float(np.max(spectrum[mask]))
    return 20.0 * math.log10(val + 1e-12)


def verify_and_correct_semitone_bleed(
    notes: list[dict[str, Any]],
    audio: np.ndarray,
    sample_rate: int,
    open_midi: list[int] | tuple[int, ...] = STANDARD_OPEN_MIDI,
    bleed_margin_db: float = 8.5,
) -> tuple[list[dict[str, Any]], int]:
    """Detect and fix adjacent-semitone mainlobe bleed (e.g. B3=246.9Hz vs C4=261.6Hz)."""
    if not notes or audio.size == 0:
        return [dict(n) for n in notes], 0

    ch_audio = _as_channels_first(audio)
    n_samples = ch_audio.shape[1]
    h1_len = max(512, int(round(0.139 * sample_rate)))
    h2_len = max(256, int(round(0.070 * sample_rate)))
    hann_h1 = np.hanning(h1_len).astype(np.float32)
    hann_h2 = np.hanning(h2_len).astype(np.float32)
    freqs_h1 = np.fft.rfftfreq(h1_len, d=1.0 / float(sample_rate))
    freqs_h2 = np.fft.rfftfreq(h2_len, d=1.0 / float(sample_rate))

    pitches_all = [_note_pitch(n, open_midi) for n in notes]
    times_all = [_note_time(n) for n in notes]
    sorted_times = sorted(times_all)
    corrected: list[dict[str, Any]] = []
    correction_count = 0

    for idx, raw in enumerate(notes):
        note = dict(raw)
        t = times_all[idx]
        p = pitches_all[idx]
        i0 = max(0, min(max(0, n_samples - h2_len), int(round(t * sample_rate))))

        seg_h1 = ch_audio[:, i0 : min(n_samples, i0 + h1_len)]
        seg_h2 = ch_audio[:, i0 : min(n_samples, i0 + h2_len)]
        spec_h1 = _power_rfft_spectrum(seg_h1, hann_h1)
        spec_h2 = _power_rfft_spectrum(seg_h2, hann_h2)
        raw_dur = _note_dur(note)
        pos_next = bisect.bisect_right(sorted_times, t + 0.025)
        obs_dur = (
            max(raw_dur, min(sorted_times[pos_next] - t, max(raw_dur, 0.095)))
            if pos_next < len(sorted_times)
            else max(raw_dur, 0.095)
        )
        dur_samples = int(round(obs_dur * sample_rate))
        for hop_ms in (0.018, 0.036):
            shift = int(round(hop_ms * sample_rate))
            if shift < dur_samples and (i0 + shift + h2_len) <= n_samples:
                s_h1 = _power_rfft_spectrum(
                    ch_audio[:, i0 + shift : min(n_samples, i0 + shift + h1_len)],
                    hann_h1,
                )
                s_h2 = _power_rfft_spectrum(
                    ch_audio[:, i0 + shift : i0 + shift + h2_len],
                    hann_h2,
                )
                spec_h1 = np.maximum(spec_h1, s_h1)
                spec_h2 = np.maximum(spec_h2, s_h2)

        def score_pitch(cand_p: int) -> tuple[float, float]:
            f0 = 440.0 * (2.0 ** ((cand_p - 69) / 12.0))
            c_h1 = _narrowband_peak_db(spec_h1, freqs_h1, f0, 0.018)
            c_h2 = _narrowband_peak_db(spec_h2, freqs_h2, 2.0 * f0, 0.024)
            return c_h1, c_h2

        cur_h1, cur_h2 = score_pitch(p)
        local_pitches = {
            pitches_all[j]
            for j in range(len(notes))
            if j != idx and abs(times_all[j] - t) <= 3.5
        }

        best_p = p
        for neighbor in (p - 1, p + 1):
            if neighbor not in local_pitches:
                continue
            nb_h1, nb_h2 = score_pitch(neighbor)
            if (nb_h1 - cur_h1) >= bleed_margin_db and (
                nb_h2 - cur_h2
            ) >= bleed_margin_db * 0.75:
                best_p = neighbor
                break

        if best_p != p:
            correction_count += 1
            note["midi"] = best_p
            note.pop("audiofret_probs", None)
            pos = valid_guitar_positions(best_p, open_midi)
            if pos:
                cur_f = _note_fret(note)
                best_s, best_f = min(pos, key=lambda sf: abs(sf[1] - cur_f))
                note = _set_time_dur_sf(note, t, _note_dur(note), best_s, best_f)
                note["midi"] = best_p

        corrected.append(note)

    return corrected, correction_count


class AcousticNoteCache:
    """Structured facade over the per-audio LRU acoustic note feature cache."""

    def __init__(self, max_buffers: int = _ACOUSTIC_NOTE_CACHE_MAX_BUFFERS) -> None:
        self.max_buffers = max(1, int(max_buffers))
        self._store: OrderedDict[
            tuple[bytes, int, tuple[int, ...]],
            dict[tuple[float, float, int], dict[str, float]],
        ] = OrderedDict()

    def buffer_key(
        self, audio: np.ndarray, sample_rate: int
    ) -> tuple[bytes, int, tuple[int, ...]]:
        ch_audio = _as_channels_first(audio)
        return (_audio_buffer_digest(ch_audio), int(sample_rate), tuple(ch_audio.shape))

    def get_buffer(
        self, audio: np.ndarray, sample_rate: int
    ) -> dict[tuple[float, float, int], dict[str, float]]:
        key = self.buffer_key(audio, sample_rate)
        entry = self._store.get(key)
        if entry is None:
            entry = {}
            self._store[key] = entry
            while len(self._store) > self.max_buffers:
                self._store.popitem(last=False)
        else:
            self._store.move_to_end(key)
        return entry

    def clear(self) -> None:
        self._store.clear()

    def __len__(self) -> int:
        return len(self._store)


TEMPORAL_SAMPLE_RATE = 22050
TEMPORAL_HOP_LENGTH = 512
TEMPORAL_N_FFT = 1024
TEMPORAL_T_MAX = 128
TEMPORAL_PRE_FRAMES = 2
TEMPORAL_N_MFCC = 40
TEMPORAL_N_MELS = 40
TEMPORAL_N_CHROMA = 12
TEMPORAL_FRAME_DIM = TEMPORAL_N_MFCC + TEMPORAL_N_MELS + TEMPORAL_N_CHROMA
TEMPORAL_STATIC_NAMES: tuple[str, ...] = (
    "pitch_norm",
    "prev_interval_norm",
    "next_interval_norm",
    "duration_log10",
)
TEMPORAL_STATIC_DIM = len(TEMPORAL_STATIC_NAMES)
TEMPORAL_CQT_FMIN_MIDI = 28


def _mono_downmix(audio: np.ndarray) -> np.ndarray:
    """Average any supported channel layout down to one float32 mono channel."""
    if audio.ndim == 1:
        return np.ascontiguousarray(audio, dtype=np.float32)
    channels = audio if audio.shape[0] <= audio.shape[1] else audio.T
    return np.ascontiguousarray(np.mean(channels, axis=0), dtype=np.float32)


def extract_note_temporal_sequence(
    audio: np.ndarray,
    sample_rate: int,
    onset_sec: float,
    duration_sec: float,
    midi_pitch: int,
    prev_interval_semitones: float = 0.0,
    next_interval_semitones: float = 0.0,
    *,
    t_max: int = TEMPORAL_T_MAX,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Slice one note into a z-normalized 92-D frame sequence with an active mask.

    Frames advance at ``TEMPORAL_HOP_LENGTH`` samples (~23.2 ms at 22.05 kHz) and
    the window starts ``TEMPORAL_PRE_FRAMES`` frames before the note onset so the
    attack lands at frame index 2. Each frame stacks 40 MFCC, 40 log-mel band and
    12 CQT chroma features; every feature is z-normalized across the note's active
    (unpadded) frames only, and trailing padded frames stay exactly zero with
    ``mask == False``. The returned static conditioning vector carries the
    normalized MIDI pitch, clamped prev/next semitone intervals, and the base-10
    log duration.

    Args:
        audio: Mono or multi-channel float waveform samples.
        sample_rate: Must equal ``TEMPORAL_SAMPLE_RATE`` (the 22 kHz corpus rate).
        onset_sec: Note onset in seconds relative to ``audio`` start.
        duration_sec: Note duration in seconds (used for the static vector only).
        midi_pitch: Sounding MIDI pitch of the note.
        prev_interval_semitones: Pitch minus previous note's pitch (semitones).
        next_interval_semitones: Next note's pitch minus this pitch (semitones).
        t_max: Maximum frame count; shorter windows are zero-padded.

    Returns:
        ``(sequence, mask, static)`` with shapes ``(t_max, 92)``, ``(t_max,)``
        boolean, and ``(4,)`` float32 respectively.

    Raises:
        ValueError: If the sample rate is not 22.05 kHz or the duration is not
            positive.
    """
    if int(sample_rate) != TEMPORAL_SAMPLE_RATE:
        raise ValueError(
            f"Temporal technique frames require {TEMPORAL_SAMPLE_RATE} Hz audio, "
            f"got {sample_rate}"
        )
    duration = float(duration_sec)
    if duration <= 0.0:
        raise ValueError("Note duration must be positive")

    limit = int(t_max)
    mono = _mono_downmix(np.asarray(audio))
    hop = TEMPORAL_HOP_LENGTH
    onset_sample = int(round(float(onset_sec) * TEMPORAL_SAMPLE_RATE))
    pre_samples = TEMPORAL_PRE_FRAMES * hop
    raw_start = onset_sample - pre_samples
    left_pad = max(0, -raw_start)
    start = max(0, raw_start)
    end_by_dur = onset_sample + int(round((duration + 0.05) * TEMPORAL_SAMPLE_RATE))
    max_end = start + max(0, limit * hop - left_pad)
    end = min(int(mono.size), max(start, end_by_dur), max_end)
    raw_segment = mono[start:end]
    if raw_segment.size > 0 and left_pad > 0:
        segment = np.concatenate(
            [np.zeros(left_pad, dtype=np.float32), raw_segment.astype(np.float32)]
        )
    else:
        segment = raw_segment
    n_avail = int(segment.size)

    sequence = np.zeros((limit, TEMPORAL_FRAME_DIM), dtype=np.float32)
    mask = np.zeros(limit, dtype=bool)
    if n_avail > 0:
        import librosa

        mfcc = librosa.feature.mfcc(
            y=segment,
            sr=TEMPORAL_SAMPLE_RATE,
            n_mfcc=TEMPORAL_N_MFCC,
            hop_length=hop,
            n_fft=TEMPORAL_N_FFT,
        )
        mel_db = librosa.power_to_db(
            librosa.feature.melspectrogram(
                y=segment,
                sr=TEMPORAL_SAMPLE_RATE,
                n_mels=TEMPORAL_N_MELS,
                hop_length=hop,
                n_fft=TEMPORAL_N_FFT,
            ),
            ref=1.0,
        )
        import warnings

        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", message=r"n_fft=\d+ is too large for input signal"
            )
            chroma = librosa.feature.chroma_cqt(
                y=segment,
                sr=TEMPORAL_SAMPLE_RATE,
                hop_length=hop,
                n_chroma=TEMPORAL_N_CHROMA,
                fmin=float(librosa.midi_to_hz(TEMPORAL_CQT_FMIN_MIDI)),
            )
        frames = np.concatenate([mfcc, mel_db, chroma], axis=0).T.astype(np.float32)
        n_feat = min(limit, int(frames.shape[0]))
        sequence[:n_feat] = frames[:n_feat]
        active = (np.arange(limit) * hop - TEMPORAL_N_FFT // 2) < n_avail
        mask[:n_feat] = active[:n_feat]

    active_rows = sequence[mask]
    if active_rows.shape[0] > 0:
        means = active_rows.mean(axis=0)
        stds = active_rows.std(axis=0)
        variable = stds > 1e-4
        normalized = np.zeros_like(active_rows)
        normalized[:, variable] = (active_rows[:, variable] - means[variable]) / stds[
            variable
        ]
        sequence[mask] = normalized.astype(np.float32)

    pitch_norm = float(np.clip((int(midi_pitch) - 24.0) / 72.0, 0.0, 1.0))
    prev_norm = float(np.clip(prev_interval_semitones, -12.0, 12.0) / 12.0)
    next_norm = float(np.clip(next_interval_semitones, -12.0, 12.0) / 12.0)
    dur_log = float(np.clip(math.log10(max(duration, 0.02)), -2.0, 1.0))
    static = np.array([pitch_norm, prev_norm, next_norm, dur_log], dtype=np.float32)
    return sequence, mask, static
