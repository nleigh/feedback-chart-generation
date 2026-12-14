"""Read-only development experiments. Run with python -m scripts.charting_study."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from src.training.metrics import _match_sorted_onsets


def compare_times(
    expected: list[float], actual: list[float], tolerance: float
) -> dict[str, Any]:
    """Match onsets once and report signed error, tails and insertions."""
    if not expected or any(t < 0 or not math.isfinite(t) for t in expected + actual):
        raise ValueError("Require a reference and finite nonnegative times")
    pairs = _match_sorted_onsets(sorted(actual), sorted(expected), tolerance + 1e-12)
    errors = np.array([(p - r) * 1000 for p, r in pairs])
    return dict(
        matches=len(pairs),
        missed=len(expected) - len(pairs),
        extra=len(actual) - len(pairs),
        f1=2 * len(pairs) / (len(expected) + len(actual)),
        median_ms=float(np.median(errors)) if pairs else None,
        p95_abs_ms=float(np.percentile(abs(errors), 95)) if pairs else None,
    )


def pulse_trial(data: dict[str, Any]) -> dict[str, Any]:
    """Score raw and tempo alternatives against independent taps."""
    from src.audio.beat_meter_tracker import repair_beat_times

    raw = data["observed"]
    if len(raw) < 2 or any(b <= a for a, b in zip(raw, raw[1:])):
        raise ValueError("Require at least two increasing pulses")
    candidates = {
        "observed": raw,
        "repair": repair_beat_times(raw),
        "half_even": raw[::2],
        "half_odd": raw[1::2],
        "double": sorted(raw + [(a + b) / 2 for a, b in zip(raw, raw[1:])]),
    }
    for name, values in data.get("decoders", {}).items():
        if name in candidates:
            raise ValueError("Duplicate decoder")
        candidates[name] = values
    return {
        name: compare_times(data["reference"], values, 0.07)
        for name, values in candidates.items()
    }


def corruption_trial() -> dict[str, Any]:
    """Exercise the actual CQT gate with a fixed pitch sequence and corrupted labels."""
    from src.training.corpus_lag import audit_cqt_lag
    from src.training.corpus_schema import CorpusNote

    sr = 22050
    y = np.zeros(10 * sr, dtype=np.float32)
    notes = []
    for i, pitch in enumerate(
        [55, 62, 60, 52, 57, 65, 58, 54, 59, 62, 67, 55, 58, 63, 56, 59]
    ):
        start = 0.6 + i * 0.51 + (i % 3) * 0.028
        t = np.arange(int(sr * 0.36)) / sr
        phase = 2 * np.pi * 440 * 2 ** ((pitch - 69) / 12) * t
        first = round(start * sr)
        y[first : first + len(t)] = np.exp(-6 * t) * (
            np.sin(phase) + 0.25 * np.sin(2 * phase)
        )
        notes.append(
            CorpusNote(
                start=start, duration=0.36, pitch=pitch, string=2, fret=pitch - 50
            )
        )

    def move(note: CorpusNote, dt: float = 0, semitones: int = 0) -> CorpusNote:
        return note.model_copy(
            update=dict(
                start=note.start + dt,
                pitch=note.pitch + semitones,
                fret=note.fret + semitones,
            )
        )

    cases = {
        "clean": notes,
        "drift": [move(n, i * 0.008) for i, n in enumerate(notes)],
        "wrong_pitch": [move(n, semitones=1) for n in notes],
        "octave": [move(n, semitones=12) for n in notes],
        "deleted_bar": notes[:4] + notes[8:],
        "duplicate": notes[:5] + notes[4:],
        "repeated_bar": notes[:4] + [move(n, 2.04) for n in notes[:4]] + notes[8:],
        "wrong_take": [move(n, (-1) ** i * 0.17) for i, n in enumerate(notes)],
    }
    for ms in (-80, -36, -35, -34, 34, 35, 36, 80):
        cases[f"offset_{ms}ms"] = [move(n, ms / 1000) for n in notes]
    result = {}
    for key, labels in cases.items():
        audit = audit_cqt_lag(y, sr, labels)
        result[key] = dict(**asdict(audit), admitted=audit.admitted, events=len(labels))
    return dict(audio_sha256=hashlib.sha256(y.tobytes()).hexdigest(), cases=result)


def lyric_trial(data: dict[str, Any]) -> list[dict[str, Any]]:
    """Flag separator disagreements without changing words or timing."""
    tracks = data["tracks"]
    if not math.isfinite(data["tolerance_ms"]) or data["tolerance_ms"] < 0:
        raise ValueError("Invalid tolerance")
    if len(tracks) < 2 or len(set(data["ids"])) != len(data["ids"]):
        raise ValueError("Require distinct occurrence IDs and multiple estimates")
    rows = []
    for uid in data["ids"]:
        spans = [track.get(uid) for track in tracks.values()]
        found = [s for s in spans if s is not None]
        if any(
            len(s) != 2 or not 0 <= s[0] < s[1] or not math.isfinite(s[1])
            for s in found
        ):
            raise ValueError("Invalid lyric interval")
        spread = max((max(edge) - min(edge) for edge in zip(*found)), default=0.0)
        rows.append(
            dict(
                id=uid,
                coverage=len(found),
                spread_ms=round(1000 * spread, 3) if len(found) > 1 else None,
                review=len(found) != len(spans) or spread * 1000 > data["tolerance_ms"],
            )
        )
    return rows


def grip_trial(data: dict[str, Any]) -> list[dict[str, Any]]:
    """Rank three exact-pitch grip paths with hand motion and shared positions."""
    from src.ml.chord_playability import compact_voicings

    opened = tuple(data["open_midi"])
    events = data["chords"]
    if not 1 <= len(events) <= 128:
        raise ValueError("Supply a short progression")
    states: dict[Any, list[tuple[float, tuple[Any, ...]]]] = {(): [(0.0, ())]}
    previous_time = -1.0
    for event in events:
        time = event["time"]
        if time < 0 or not math.isfinite(time) or time <= previous_time:
            raise ValueError("Require increasing chord times")
        if event.get("held") or event.get("techniques"):
            raise ValueError("Only separated plain chords supported")
        choices = compact_voicings(
            tuple(event["pitches"]), opened, max_fret=data.get("max_fret", 19)
        )
        if "lock" in event:
            choices = [g for g in choices if g == tuple(map(tuple, event["lock"]))]
        if not choices or len(choices) > 128:
            raise ValueError("No bounded feasible grip search for this chord")
        next_states = {}
        for grip in choices:
            frets = [f for _, f in grip if f]
            centre = min(frets, default=0)
            span = max(frets, default=0) - centre
            candidates = []
            for prior, paths in states.items():
                old = min((f for _, f in prior if f), default=0)
                movement = (
                    abs(old - centre) / (time - previous_time) if old and centre else 0
                )
                changed = len(set(grip) - set(prior))
                for cost, path in paths:
                    candidates.append(
                        (cost + movement + span + changed, path + (grip,))
                    )
            next_states[grip] = sorted(candidates)[:3]
        states = next_states
        previous_time = time
    return [
        dict(cost=round(score, 4), grips=path)
        for score, path in sorted(item for paths in states.values() for item in paths)[
            :3
        ]
    ]


def attribution_trial(data: dict[str, Any]) -> dict[str, Any]:
    """Compare frozen decisions against reviewed events by section and contributor."""
    rows = data["events"]
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Need distinct event IDs")
    output = {}
    for name, decisions in data["runs"].items():
        if set(decisions) != {r["id"] for r in rows}:
            raise ValueError("Each run must cover the same candidate set")
        groups: dict[str, Any] = {}
        for row in rows:
            prediction = decisions[row["id"]]
            ref = row["reference"]
            stats = groups.setdefault(
                row["section"],
                dict(
                    total=0,
                    abstained=0,
                    missed=0,
                    false_attacks=0,
                    wrong_player=0,
                    wrong_role=0,
                    wrong_string=0,
                    curves=0,
                    curve_mae_cents=[],
                ),
            )
            stats["total"] += 1
            if prediction is None:
                stats["abstained"] += 1
                continue
            if ref is None:
                stats["false_attacks"] += int(bool(prediction))
            elif not prediction:
                stats["missed"] += 1
            else:
                for key in ("role", "player", "string"):
                    if key in ref:
                        stats["wrong_" + key] += int(ref[key] != prediction.get(key))
                if "cents" in ref and "cents" in prediction:
                    a, b = (
                        np.asarray(v["cents"], dtype=float) for v in (ref, prediction)
                    )
                    if (
                        a.ndim != 1
                        or a.shape != b.shape
                        or not a.size
                        or not np.isfinite(a - b).all()
                    ):
                        raise ValueError(
                            "Supply finite curves sampled on a common grid"
                        )
                    stats["curves"] += 1
                    stats["curve_mae_cents"].append(float(np.mean(abs(a - b))))
        for stats in groups.values():
            errors = stats["curve_mae_cents"]
            stats["curve_mae_cents"] = float(np.mean(errors)) if errors else None
        output[name] = groups
    return output


def video_trial(data: dict[str, Any]) -> list[dict[str, Any]]:
    """Check independent shot anchors and require a selection per shot."""
    limit = data["limit_ms"]
    if not math.isfinite(limit) or limit <= 0:
        raise ValueError("Set a positive sync limit")
    output = []
    for shot in data["shots"]:
        offsets = shot.get("offset_ms", [])
        valid = len(offsets) == 3 and all(math.isfinite(v) for v in offsets)
        drift = max(offsets) - min(offsets) if valid else None
        usable = (
            valid
            and max(map(abs, offsets)) <= limit
            and drift <= limit
            and all(
                shot.get(k) is True
                for k in (
                    "take_verified",
                    "visible",
                    "continuous",
                    "selected",
                    "motion_verified",
                )
            )
        )
        output.append(dict(id=shot["id"], drift_ms=drift, audio_only=not usable))
    return output


def practice_trial(data: dict[str, Any]) -> dict[str, Any]:
    """Evaluate held-out song attempts for one consenting player, without persistence."""
    if data.get("opt_in") is not True:
        raise ValueError("Local attempt analysis requires opt-in")
    history: dict[tuple[str, float], list[float]] = {}
    songs = set()
    results = []
    previous = -1.0
    for row in data["attempts"]:
        time = row["time"]
        if not math.isfinite(time) or time <= previous:
            raise ValueError("Attempts must be chronological")
        previous = time
        if (
            row.get("verified") is not True
            or row.get("withdrawn")
            or row.get("dropout")
            or row.get("disputed")
        ):
            continue
        key = (row["setup"], row["speed"])
        past = history.setdefault(key, [])
        actual = row["correct"] / row["total"] if row["total"] > 0 else -1
        baseline = row["song_prior"]
        if not (
            0 <= actual <= 1
            and 0 <= baseline <= 1
            and math.isfinite(key[1])
            and key[1] > 0
        ):
            raise ValueError("Invalid attempt or independent song prior")
        if row["song"] not in songs:
            player = float(np.mean(past)) if len(past) >= 3 else baseline
            results.append(
                dict(
                    support=len(past),
                    song_error=abs(actual - baseline),
                    player_error=abs(actual - player),
                    combined_error=abs(actual - (player + baseline) / 2),
                )
            )
        songs.add(row["song"])
        past.append(actual)
    return dict(
        held_out=results,
        mae={
            key: float(np.mean([r[key] for r in results]))
            for key in ("song_error", "player_error", "combined_error")
        }
        if results
        else {},
    )


def audition_trial(data: dict[str, Any]) -> dict[str, Any]:
    """Collect every overlapping note in a score-conditioned audition request."""
    from src.models.chord_events import flatten_chord_notes

    start, end = data["crop"]
    if not 0 <= start < end or not 1.1 - 1e-9 <= end - start <= 12 + 1e-9:
        raise ValueError("Invalid audition crop")
    for key in ("audio", "stem", "model"):
        if len(data[key]) != 64 or set(data[key]) - set("0123456789abcdef"):
            raise ValueError("Require lowercase SHA-256 identities")
    notes = []
    for i, n in enumerate(flatten_chord_notes(data["arrangement"])):
        onset = n.get("time", n.get("t"))
        release = onset + n["duration"]
        if not 0 <= onset < release or not math.isfinite(release):
            raise ValueError("Supply explicit positive note durations")
        if onset < end and release > start:
            if not 0 <= n["string"] < len(data["open_midi"]) or n["fret"] < 0:
                raise ValueError("Invalid string or fret")
            pitch = data["open_midi"][n["string"]] + n["fret"]
            notes.append(
                dict(index=i, pitch=pitch, onset=onset - start, release=release - start)
            )
    if len(notes) > 96:
        raise ValueError("Select a narrower phrase")
    selected = [n for n in notes if n["index"] == data["index"]]
    if not selected:
        raise ValueError("Selection outside crop")
    target = selected[0]
    if any(
        n != target
        and n["pitch"] == target["pitch"]
        and n["onset"] < target["release"]
        and n["release"] > target["onset"]
        for n in notes
    ):
        raise ValueError("Ambiguous unison")
    return dict(
        request_sha256=hashlib.sha256(
            json.dumps(data, sort_keys=True, allow_nan=False).encode()
        ).hexdigest(),
        notes=notes,
        index=data["index"],
    )


def main() -> None:
    """Read one experiment and print its unapproved measurements."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = {
        "audition": audition_trial,
        "attribution": attribution_trial,
        "video": video_trial,
        "practice": practice_trial,
        "pulse": pulse_trial,
        "lyrics": lyric_trial,
        "grips": grip_trial,
    }
    parser.add_argument("study", choices=["corrupt", *commands])
    parser.add_argument("input", type=Path, nargs="?")
    args = parser.parse_args()
    if args.study == "corrupt":
        if args.input:
            parser.error("Synthetic controls take no input")
        result: Any = corruption_trial()
    else:
        if not args.input:
            parser.error("Provide an experiment JSON file")
        result = commands[args.study](json.loads(args.input.read_bytes()))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
