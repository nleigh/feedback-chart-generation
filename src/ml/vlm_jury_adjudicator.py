"""Phase C split-jury resolution and voicing/technique application helpers."""

from __future__ import annotations

from typing import Any

from src.ml.lead_tab_refiner import STANDARD_OPEN_MIDI
from src.models.chart import CanonicalNote
from src.models.playability import validate_string_intervals


def _clear_pruned_technique_payload(note: dict[str, Any], tech: str) -> None:
    if tech == "slide":
        note.pop("slide_to_fret", None)
        note.pop("sl", None)
    elif tech == "bend":
        note.pop("bend_value", None)
        note.pop("bend_points", None)
        note.pop("bn", None)
        note.pop("bnv", None)
    elif tech == "hammer_on":
        note.pop("ho", None)
    elif tech == "pull_off":
        note.pop("po", None)
    elif tech == "palm_mute":
        note.pop("pm", None)
    elif tech == "vibrato":
        note.pop("vb", None)


def _note_time(note: dict[str, Any]) -> float:
    return float(note.get("t", note.get("time", 0.0)))


def _resolve_note_index(
    notes: list[dict[str, Any]],
    hint_idx: int | None,
    target_t: float | None,
    target_midi: int | None,
    used: set[int] | None = None,
) -> int | None:
    blocked = used or set()
    if (
        isinstance(hint_idx, int)
        and 0 <= hint_idx < len(notes)
        and hint_idx not in blocked
    ):
        cand = notes[hint_idx]
        t_ok = target_t is None or abs(_note_time(cand) - target_t) <= 0.025
        m_val = cand.get("midi", cand.get("expectedMidi"))
        m_ok = target_midi is None or m_val is None or int(m_val) == target_midi
        if t_ok and m_ok:
            return hint_idx
    if target_t is None:
        return None
    matches: list[int] = []
    for idx, cand in enumerate(notes):
        if idx in blocked or abs(_note_time(cand) - target_t) > 0.025:
            continue
        cand_m = cand.get("midi", cand.get("expectedMidi"))
        if target_midi is None or cand_m is None or int(cand_m) == target_midi:
            matches.append(idx)
    if not matches:
        return None
    return min(matches, key=lambda idx: abs(_note_time(notes[idx]) - target_t))


def filter_boundary_safe_voicing(
    notes: list[dict[str, Any]],
    win_indices: list[int],
    proposed: list[dict[str, Any]],
    *,
    max_boundary_jump: int = 6,
    boundary_sec: float = 0.35,
) -> tuple[bool, str]:
    """Validate that a candidate window voicing is ergonomic at t0/t1 boundaries.

    Rejects candidate voicings that create >= ``max_boundary_jump`` fret jumps
    within <= ``boundary_sec`` against the immediately preceding or following
    pinned boundary note, or that collide on the same string with an active
    pre-crop bend or sustain.
    """
    if not win_indices or len(win_indices) != len(proposed):
        return False, "mismatched_window"
    win_set = set(win_indices)
    first_idx = min(win_indices)
    last_idx = max(win_indices)

    def _note_fret(n: dict[str, Any]) -> int:
        return int(n.get("fret", n.get("f", 0)))

    def _note_string(n: dict[str, Any]) -> int:
        return int(n.get("string", n.get("s", 0)))

    def _note_dur(n: dict[str, Any]) -> float:
        return float(n.get("dur", n.get("d", n.get("duration", 0.0))))

    first_prop = proposed[0]
    last_prop = proposed[-1]
    t_first = _note_time(first_prop)
    t_last = _note_time(last_prop)
    f_first = _note_fret(first_prop)
    f_last = _note_fret(last_prop)
    s_first = _note_string(first_prop)

    prev_candidates = [i for i in range(first_idx) if i not in win_set]
    if prev_candidates:
        prev_note = notes[prev_candidates[-1]]
        dt_left = t_first - _note_time(prev_note)
        prev_f = _note_fret(prev_note)
        if 0.0 <= dt_left <= boundary_sec and f_first > 0 and prev_f > 0:
            if abs(f_first - prev_f) >= max_boundary_jump:
                return False, "left_boundary_jump"
        prev_end = _note_time(prev_note) + _note_dur(prev_note)
        has_bend = bool(
            prev_note.get("bend_points")
            or prev_note.get("bnv")
            or "bend" in (prev_note.get("techniques") or ())
        )
        if (
            has_bend
            and _note_string(prev_note) == s_first
            and prev_end > t_first - 0.02
        ):
            return False, "left_boundary_bend_collision"

    next_candidates = [i for i in range(last_idx + 1, len(notes)) if i not in win_set]
    if next_candidates:
        next_note = notes[next_candidates[0]]
        dt_right = _note_time(next_note) - t_last
        next_f = _note_fret(next_note)
        if 0.0 <= dt_right <= boundary_sec and f_last > 0 and next_f > 0:
            if abs(next_f - f_last) >= max_boundary_jump:
                return False, "right_boundary_jump"

    return True, "ok"


def checked_voicing(
    notes: list[dict[str, Any]],
    indices: list[int],
    current: list[dict[str, Any]],
    proposed: list[dict[str, Any]],
    open_midi: list[int] | tuple[int, ...],
) -> list[dict[str, Any]] | None:
    """Accept a fingering only if it preserves the queued events and playability."""
    if (
        not indices
        or len(indices) != len(current)
        or len(indices) != len(proposed)
        or any(
            isinstance(idx, bool)
            or not isinstance(idx, int)
            or not 0 <= idx < len(notes)
            for idx in indices
        )
        or len(set(indices)) != len(indices)
        or len(open_midi) != 6
        or any(
            isinstance(pitch, bool)
            or not isinstance(pitch, int)
            or not 0 <= pitch <= 127
            for pitch in open_midi
        )
    ):
        return None
    updated = list(notes)
    touched_strings: set[int] = set()
    try:
        for idx, before, after in zip(indices, current, proposed, strict=True):
            actual, expected, candidate = map(
                CanonicalNote.model_validate, (notes[idx], before, after)
            )
            if (
                (actual.string, actual.fret) != (expected.string, expected.fret)
                or any(abs(actual.t - n.t) > 0.000051 for n in (expected, candidate))
                or any(abs(actual.d - n.d) > 0.000051 for n in (expected, candidate))
                or open_midi[actual.string] + actual.fret
                != open_midi[candidate.string] + candidate.fret
            ):
                return None
            if (actual.string, actual.fret) == (candidate.string, candidate.fret):
                continue
            if actual.techniques or any(
                notes[idx].get(key)
                for key in (
                    "slide_to_fret",
                    "sl",
                    "bend_value",
                    "bend_points",
                    "bn",
                    "bnv",
                    "ho",
                    "po",
                    "pm",
                    "vb",
                )
            ):
                return None
            touched_strings.update((actual.string, candidate.string))
            revised = dict(notes[idx], string=candidate.string, fret=candidate.fret)
            for alias, value in (("s", candidate.string), ("f", candidate.fret)):
                if alias in revised:
                    revised[alias] = value
            updated[idx] = revised
        if not touched_strings:
            return None
        validate_string_intervals(
            [n for n in updated if n.get("string", n.get("s")) in touched_strings]
        )
    except ValueError:
        return None
    return updated


def apply_vision_jury_voicing_resolutions(
    notes: list[dict[str, Any]],
    resolutions: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], int]:
    """Apply flipped Task B (voicing) and Task C (technique) Jury decisions to a chart."""
    updated = [dict(n) for n in notes]
    applied = 0
    for res in resolutions:
        if not res.get("flipped"):
            continue
        task = str(res.get("task", "")).lower().strip()
        if task == "task_b":
            winner = res.get("jury_winner")
            if winner not in ("A", "B"):
                continue
            current = list(res.get("notes_current") or [])
            challenger = list(res.get("notes_challenger") or [])
            revision = checked_voicing(
                updated,
                list(res.get("win_indices") or []),
                current if winner == "B" else challenger,
                challenger if winner == "B" else current,
                res.get("open_midi") or STANDARD_OPEN_MIDI,
            )
            if revision is not None:
                updated = revision
                applied += 1
        elif task == "task_c":
            raw_idx = res.get("note_idx")
            tech = str(res.get("technique", "")).strip()
            if not tech:
                continue
            raw_meta = res.get("note_meta")
            meta: dict[str, Any] = raw_meta if isinstance(raw_meta, dict) else {}
            t_raw = res.get("t", meta.get("t"))
            m_raw = meta.get("midi")
            note_idx = _resolve_note_index(
                updated,
                raw_idx if isinstance(raw_idx, int) else None,
                float(t_raw) if isinstance(t_raw, (int, float)) else None,
                int(m_raw) if isinstance(m_raw, int) else None,
            )
            if note_idx is None:
                continue
            event_id = res.get("review_event_id")
            if event_id:
                matches = [
                    i
                    for i, note in enumerate(updated)
                    if note.get("review_event_id") == event_id
                ]
                if len(matches) != 1:
                    continue
                note_idx = matches[0]
                actual = updated[note_idx]
                if (
                    t_raw is None
                    or abs(_note_time(actual) - float(t_raw)) > 0.001
                    or any(
                        actual.get(k, actual.get(alias)) != meta.get(k)
                        for k, alias in (("string", "s"), ("fret", "f"))
                    )
                ):
                    continue
            elif "string" in meta and "fret" in meta and t_raw is not None:
                matches = [
                    idx
                    for idx, note in enumerate(updated)
                    if abs(_note_time(note) - float(t_raw)) <= 0.001
                    and all(note.get(k) == meta[k] for k in ("string", "fret"))
                ]
                if len(matches) != 1:
                    continue
                note_idx = matches[0]
            cur_techs = list(updated[note_idx].get("techniques") or [])
            if res.get("jury_confirmed"):
                keys = {
                    "bend": ("bend_value", "bend_points", "bn", "bnv"),
                    "slide": ("slide_to_fret", "sl"),
                    "hammer_on": ("ho",),
                    "pull_off": ("po",),
                    "palm_mute": ("pm",),
                    "vibrato": ("vb",),
                }.get(tech, ())
                payload = res.get("technique_payload") or {}
                if tech in {"slide", "bend"} and not any(
                    k in payload or k in updated[note_idx] for k in keys
                ):
                    continue
                updated[note_idx].update({k: payload[k] for k in keys if k in payload})
                if tech not in cur_techs:
                    cur_techs.append(tech)
                updated[note_idx]["techniques"] = cur_techs
                updated[note_idx]["technique_vlm_verified"] = True
            else:
                cur_techs = [t_name for t_name in cur_techs if t_name != tech]
                if cur_techs:
                    updated[note_idx]["techniques"] = cur_techs
                else:
                    updated[note_idx].pop("techniques", None)
                _clear_pruned_technique_payload(updated[note_idx], tech)
            applied += 1
    return updated, applied
