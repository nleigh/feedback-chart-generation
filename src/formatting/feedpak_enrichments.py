"""FeedBack-native song timeline, harmonic key detection, and inline tone blocks."""

from __future__ import annotations

from typing import Any

import numpy as np

from src.ml.lead_tab_refiner import STANDARD_OPEN_MIDI

_PC_NAMES = ("C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B")

_SCALE_TEMPLATES: dict[str, np.ndarray] = {
    "major": np.array(
        [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88],
        dtype=np.float64,
    ),
    "minor": np.array(
        [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17],
        dtype=np.float64,
    ),
    "dorian": np.array(
        [6.20, 2.20, 3.70, 5.20, 2.30, 3.80, 2.40, 4.90, 2.60, 4.10, 3.40, 2.50],
        dtype=np.float64,
    ),
    "mixolydian": np.array(
        [6.25, 2.20, 3.60, 2.35, 4.65, 3.95, 2.35, 5.10, 2.40, 3.70, 3.90, 2.45],
        dtype=np.float64,
    ),
}

_TONE_DISPLAY_MAP: dict[str, str] = {
    "clean_chorus": "Clean",
    "crunch_rhythm": "Crunch",
    "high_gain_distortion": "High Gain",
    "delay_solo_lead": "Lead Delay",
}


def build_song_timeline_payload(
    beats: list[dict[str, Any]],
    sections: list[dict[str, Any]],
    *,
    time_signatures: list[dict[str, Any]] | None = None,
    min_bpm_shift: float = 1.5,
) -> dict[str, Any]:
    """Build a FeedBack ``song_timeline.json`` payload (spec §7.4)."""
    clean_beats: list[dict[str, Any]] = []
    for b in sorted(beats, key=lambda item: float(item.get("time", 0.0))):
        t = round(max(0.0, float(b.get("time", 0.0))), 4)
        m = int(b.get("measure", -1))
        if clean_beats and clean_beats[-1]["time"] == t:
            continue
        clean_beats.append({"time": t, "measure": m})

    clean_sections: list[dict[str, Any]] = []
    for idx, sec in enumerate(
        sorted(
            sections,
            key=lambda item: float(item.get("time", item.get("start_time", 0.0))),
        ),
        1,
    ):
        t = round(max(0.0, float(sec.get("time", sec.get("start_time", 0.0)))), 4)
        name = str(sec.get("name") or f"section_{idx}").strip() or f"section_{idx}"
        num = int(sec.get("number", 1))
        clean_sections.append({"time": t, "name": name, "number": num})

    tempos: list[dict[str, Any]] = []
    if len(clean_beats) >= 2:
        ibis = [
            clean_beats[i + 1]["time"] - clean_beats[i]["time"]
            for i in range(len(clean_beats) - 1)
            if clean_beats[i + 1]["time"] > clean_beats[i]["time"]
        ]
        valid_ibis = [d for d in ibis if 0.18 <= d <= 2.0]
        if valid_ibis:
            win = 8
            last_bpm: float | None = None
            for idx in range(0, len(clean_beats) - 1, 4):
                seg = [
                    clean_beats[j + 1]["time"] - clean_beats[j]["time"]
                    for j in range(idx, min(len(clean_beats) - 1, idx + win))
                    if 0.18
                    <= (clean_beats[j + 1]["time"] - clean_beats[j]["time"])
                    <= 2.0
                ]
                if not seg:
                    continue
                bpm = round(60.0 / float(np.median(seg)), 2)
                if last_bpm is None or abs(bpm - last_bpm) >= min_bpm_shift:
                    tempos.append({"time": clean_beats[idx]["time"], "bpm": bpm})
                    last_bpm = bpm
    if not tempos:
        tempos = [{"time": 0.0, "bpm": 120.0}]

    ts_list: list[dict[str, Any]] = []
    if time_signatures:
        for ev in sorted(time_signatures, key=lambda x: float(x.get("time", 0.0))):
            ts_pair = ev.get("ts")
            if isinstance(ts_pair, (list, tuple)) and len(ts_pair) == 2:
                num, den = int(ts_pair[0]), int(ts_pair[1])
                if num >= 1 and den >= 1:
                    t_ev = round(max(0.0, float(ev.get("time", 0.0))), 4)
                    if not ts_list or ts_list[-1]["ts"] != [num, den]:
                        ts_list.append({"time": t_ev, "ts": [num, den]})
    if not ts_list:
        ts_list = [{"time": 0.0, "ts": [4, 4]}]

    return {
        "beats": clean_beats,
        "sections": clean_sections,
        "tempos": tempos,
        "time_signatures": ts_list,
    }


def _score_key_histogram(hist: np.ndarray) -> tuple[str, str, float]:
    norm = float(np.linalg.norm(hist))
    if norm <= 1e-9:
        return "C", "major", 0.0
    h_unit = hist / norm
    best_key = "C"
    best_scale = "major"
    best_score = -1e9
    for scale_name, tmpl in _SCALE_TEMPLATES.items():
        t_mean = tmpl - float(np.mean(tmpl))
        t_norm = float(np.linalg.norm(t_mean))
        t_unit = t_mean / max(1e-9, t_norm)
        bias = 0.03 if scale_name in ("major", "minor") else 0.0
        for root in range(12):
            rotated = np.roll(t_unit, root)
            score = float(np.dot(h_unit, rotated)) + bias
            if score > best_score:
                best_score = score
                best_key = _PC_NAMES[root]
                best_scale = scale_name
    return best_key, best_scale, best_score


def detect_song_key_events(
    notes: list[dict[str, Any]],
    beats: list[dict[str, Any]],
    duration: float,
    open_midi: list[int] | tuple[int, ...] = STANDARD_OPEN_MIDI,
    *,
    audio_chroma: np.ndarray | None = None,
    window_bars: int = 8,
    modulation_margin: float = 0.12,
) -> dict[str, Any]:
    """Infer song-level key/scale events for FeedBack ``keys.json`` (spec §7.7)."""
    note_events: list[tuple[float, float, int]] = []
    for n in notes:
        t = float(n.get("t", n.get("time", 0.0)))
        d = max(0.05, float(n.get("d", n.get("sus", n.get("dur", 0.15)))))
        midi = n.get("expectedMidi", n.get("midi", n.get("pitch")))
        if midi is None:
            s = int(n.get("string", n.get("s", 0)))
            f = int(n.get("fret", n.get("f", 0)))
            if 0 <= s < len(open_midi):
                midi = int(open_midi[s]) + f
        if midi is not None:
            note_events.append((t, d, int(midi) % 12))

    if not note_events and audio_chroma is not None and audio_chroma.size >= 12:
        hist = np.mean(audio_chroma, axis=-1) if audio_chroma.ndim > 1 else audio_chroma
        key_name, scale_name, _ = _score_key_histogram(
            np.asarray(hist[:12], dtype=np.float64)
        )
        return {
            "version": 1,
            "events": [{"t": 0.0, "key": key_name, "scale": scale_name}],
        }

    if not note_events:
        return {"version": 1, "events": []}

    global_hist = np.zeros(12, dtype=np.float64)
    for _, d, pc in note_events:
        global_hist[pc] += min(d, 2.0)
    g_key, g_scale, _ = _score_key_histogram(global_hist)

    measure_times = [float(b["time"]) for b in beats if int(b.get("measure", -1)) >= 1]
    if len(measure_times) < window_bars * 2:
        return {"version": 1, "events": [{"t": 0.0, "key": g_key, "scale": g_scale}]}

    windows: list[tuple[float, str, str, float, np.ndarray]] = []
    for idx in range(0, len(measure_times), window_bars):
        t0 = measure_times[idx]
        t1 = (
            measure_times[idx + window_bars]
            if idx + window_bars < len(measure_times)
            else duration + 0.1
        )
        w_hist = np.zeros(12, dtype=np.float64)
        count = 0
        for t, d, pc in note_events:
            if t0 <= t < t1:
                w_hist[pc] += min(d, 2.0)
                count += 1
        if count >= 6:
            wk, ws, wscore = _score_key_histogram(w_hist)
            windows.append((round(t0, 3), wk, ws, wscore, w_hist))

    if len(windows) < 2:
        return {"version": 1, "events": [{"t": 0.0, "key": g_key, "scale": g_scale}]}

    cur_key, cur_scale = windows[0][1], windows[0][2]
    events: list[dict[str, Any]] = [{"t": 0.0, "key": cur_key, "scale": cur_scale}]

    i = 1
    while i < len(windows):
        t_win, cand_k, cand_s, cand_score, cand_hist = windows[i]
        if (cand_k, cand_s) != (cur_key, cur_scale):
            cur_root = _PC_NAMES.index(cur_key)
            cur_tmpl = _SCALE_TEMPLATES[cur_scale]
            cur_unit = (cur_tmpl - float(np.mean(cur_tmpl))) / max(
                1e-9, float(np.linalg.norm(cur_tmpl - float(np.mean(cur_tmpl))))
            )
            h_unit = cand_hist / max(1e-9, float(np.linalg.norm(cand_hist)))
            cur_score = float(np.dot(h_unit, np.roll(cur_unit, cur_root))) + (
                0.03 if cur_scale in ("major", "minor") else 0.0
            )
            confirmed = (
                (cand_score - cur_score) >= modulation_margin
                and i + 1 < len(windows)
                and (windows[i + 1][1], windows[i + 1][2]) == (cand_k, cand_s)
            )
            if confirmed:
                cur_key, cur_scale = cand_k, cand_s
                events.append({"t": t_win, "key": cur_key, "scale": cur_scale})
        i += 1

    return {"version": 1, "events": events}


def build_feedback_tone_block(
    section_tones: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """Convert ``detect_section_guitar_tones`` entries to FeedBack inline ``tones``."""
    if not section_tones:
        return None
    ordered = sorted(
        (t for t in section_tones if isinstance(t, dict)),
        key=lambda item: float(item.get("time", 0.0)),
    )
    if not ordered:
        return None

    def _label(entry: dict[str, Any]) -> str:
        raw = str(entry.get("tone") or entry.get("name") or "").strip()
        return _TONE_DISPLAY_MAP.get(raw, raw or "Clean")

    base = _label(ordered[0])
    changes: list[dict[str, Any]] = []
    last_name = base
    for entry in ordered[1:]:
        name = _label(entry)
        if name != last_name:
            t_val = round(max(0.0, float(entry.get("time", 0.0))), 3)
            changes.append({"t": t_val, "name": name})
            last_name = name
    return {"base": base, "changes": changes}
