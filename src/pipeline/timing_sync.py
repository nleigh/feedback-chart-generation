"""Advisory sync check against the final FeedPak, independent of player settings."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any
from zipfile import BadZipFile, ZipFile

import numpy as np
import soundfile as sf
from yaml import YAMLError

from src.audio.timing_evidence import AttackEvidence, decode_attacks, lag_profile
from src.models.chart import CanonicalNote
from src.models.tuning import resolve_open_midi
from src.packaging.validation import (
    read_feedpak_manifest,
    read_feedpak_notes,
    validate_package,
)
from src.utils.atomic_io import write_json_atomic
from src.utils.hashing import file_sha256

_REVIEW_MS = 40


def _attacks(archive: ZipFile, entry: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    notes = read_feedpak_notes(archive, entry["id"], validate=False)
    _, open_midi = resolve_open_midi(
        entry["tuning"], entry["capo"], is_bass=entry.get("type") == "bass"
    )
    pitches: dict[float, int] = {}
    for raw in notes:
        note = CanonicalNote.model_validate(raw)
        pitch = open_midi[note.string] + note.fret
        pitches[note.t] = max(pitches.get(note.t, 0), pitch)
    return np.array(list(pitches)), np.array(list(pitches.values()), dtype=int)


def _measure(
    evidence: AttackEvidence, times: np.ndarray, midi: np.ndarray
) -> dict[str, Any]:
    wide = lag_profile(evidence, times, midi, pitched=False)
    tonal = lag_profile(evidence, times, midi, pitched=True)
    a, b = wide["lag_ms"], tonal["lag_ms"]
    if a is None or b is None:
        status = "inconclusive"
    elif abs(a - b) >= _REVIEW_MS:
        status = "conflict"
    elif min(a, b) >= _REVIEW_MS:
        status = "early"
    elif max(a, b) <= -_REVIEW_MS:
        status = "late"
    elif max(abs(a), abs(b)) >= _REVIEW_MS:
        status = "borderline"
    else:
        status = "consistent"
    return {"status": status, "broadband": wide, "pitched": tonal}


def _part(
    evidence: AttackEvidence,
    times: np.ndarray,
    midi: np.ndarray,
    duration: float,
    joins: list[float],
) -> dict[str, Any]:
    overall = _measure(evidence, times, midi)
    issues: list[str] = []

    def region(start: float, end: float) -> dict[str, Any]:
        take = (times >= start) & (times < end)
        result = _measure(evidence, times[take], midi[take])
        return {
            "start_s": round(start, 3),
            "end_s": round(end, 3),
            "status": result["status"],
            "attacks": result["broadband"]["attacks"],
            "broadband_ms": result["broadband"]["lag_ms"],
            "pitched_ms": result["pitched"]["lag_ms"],
        }

    thirds = [region(i * duration / 3, (i + 1) * duration / 3) for i in range(3)]
    windows = (
        [
            region(float(start), min(start + 60.0, duration))
            for start in range(0, math.ceil(duration), 60)
        ]
        if duration > 60
        else []
    )
    boundaries: list[dict[str, Any]] = [
        {
            "join_s": cut,
            "before": region(max(0.0, cut - 15), cut),
            "after": region(cut, min(duration, cut + 15)),
        }
        for cut in joins
    ]
    if overall["status"] not in ("consistent", "inconclusive"):
        issues.append("global_" + overall["status"])
    for label, regions in [("third", thirds), ("window", windows)]:
        if any(r["status"] not in ("consistent", "inconclusive") for r in regions):
            issues.append(label + "_offset_or_conflict")
    if any(
        r["status"] not in ("consistent", "inconclusive")
        for pair in boundaries
        for r in (pair["before"], pair["after"])
    ):
        issues.append("check_join")
    first, last = thirds[0], thirds[-1]
    change = _change(first, last)
    if change is not None and abs(change) >= _REVIEW_MS:
        issues.append("changing_lag")
    for pair in boundaries:
        step = _change(pair["before"], pair["after"])
        pair["change_ms"] = step
        if step is not None and abs(step) >= _REVIEW_MS and "join_step" not in issues:
            issues.append("join_step")
    status = "consistent"
    if issues:
        status = "review"
    elif (
        overall["status"] == "inconclusive"
        or any(r["status"] == "inconclusive" for r in thirds)
        or any(
            r["status"] == "inconclusive"
            for pair in boundaries
            for r in (pair["before"], pair["after"])
        )
    ):
        status = "inconclusive"
    elif any(r["status"] == "inconclusive" for r in windows):
        status = "partial"
    return {
        "status": status,
        "issues": issues,
        "attacks": len(times),
        "overall": overall,
        "thirds": thirds,
        "last_minus_first_ms": change,
        "joins": boundaries,
        "minute_windows": len(windows),
        "unresolved_minutes": [
            r["start_s"] for r in windows if r["status"] == "inconclusive"
        ],
        "flagged_minutes": [
            r for r in windows if r["status"] not in ("consistent", "inconclusive")
        ],
    }


def _change(a: dict[str, Any], b: dict[str, Any]) -> int | None:
    if {a["status"], b["status"]} & {"inconclusive", "conflict"}:
        return None
    return round(sum(b[k] - a[k] for k in ("broadband_ms", "pitched_ms")) / 2)


def _analyze(
    archive: ZipFile, duration: float, manifest: dict[str, Any], joins: list[float]
) -> dict[str, Any]:
    stems = {s["id"].casefold(): s["file"] for s in manifest["stems"]}
    entries = [
        e
        for e in manifest["arrangements"]
        if e.get("type", "lead") in {"lead", "rhythm", "bass"}
    ]
    if not entries or "full" not in stems:
        return {
            "status": "inconclusive",
            "reason": "no_guitar_routes" if not entries else "no_full_mix",
        }
    routes = {e["id"]: _attacks(archive, e) for e in entries}
    pitches = sorted({int(m) for _, midi in routes.values() for m in midi})
    if not pitches:
        return {"status": "inconclusive", "reason": "no_chart_attacks"}
    with archive.open(stems["full"]) as stream, sf.SoundFile(stream) as source:
        evidence = decode_attacks(source, duration, pitches)
    parts = {}
    for entry in entries:
        key = entry["id"]
        times, midi = routes[key]
        parts[key] = {
            "name": entry["name"],
            **_part(evidence, times, midi, duration, joins),
        }
    del evidence
    for stem in ("guitar", "bass"):
        key = "lead" if stem == "guitar" else "bass"
        if key not in routes or stem not in stems:
            continue
        times, midi = routes[key]
        if not len(times):
            continue
        with archive.open(stems[stem]) as stream, sf.SoundFile(stream) as source:
            isolated = decode_attacks(source, duration, sorted(set(midi.tolist())))
        check = _part(isolated, times, midi, duration, joins)
        del isolated
        part = parts[key]
        part["stem"] = {"id": stem, **check}
        if check["status"] == "review":
            part["issues"].append("check_" + stem + "_stem")
            part["status"] = "review"
    status = next(
        s
        for s in ("review", "inconclusive", "partial", "consistent")
        if any(p["status"] == s for p in parts.values())
    )
    return {"status": status, "parts": parts}


def check_timing_sync(
    feedpak: Path,
    *,
    joins: list[float] | None = None,
    expected_sha256: str | None = None,
    validated: bool = False,
) -> dict[str, Any]:
    """Measure chart attacks against one snapshot of the packaged audio."""
    report: dict[str, Any] = {
        "schema": "timing-sync-v1",
        "status": "unavailable",
        "lag_sign": "audio minus chart in ms, positive means early chart",
        "review_ms": _REVIEW_MS,
        "playback": "Check active FeedBack audio, chart and display clocks separately.",
    }
    try:
        with feedpak.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
            report["feedpak_sha256"] = digest
            if expected_sha256 is not None and digest != expected_sha256:
                return {**report, "reason": "digest_mismatch"}
            stream.seek(0)
            with ZipFile(stream) as archive:
                if not validated:
                    validate_package(archive)
                manifest = read_feedpak_manifest(archive)
                duration = float(manifest["duration"])
                cuts = sorted(set(joins or []))
                if any(not 0 < cut < duration for cut in cuts):
                    return {**report, "reason": "join_outside_audio"}
                report["duration_s"] = duration
                result = _analyze(archive, duration, manifest, cuts)
        if file_sha256(feedpak) != digest:
            return {**report, "reason": "changed_during_check"}
        return {**report, **result}
    except (
        OSError,
        BadZipFile,
        YAMLError,
        ValueError,
        TypeError,
        KeyError,
        IndexError,
        RuntimeError,
        OverflowError,
        EOFError,
    ) as exc:
        return {**report, "reason": f"{type(exc).__name__}: {str(exc)[:160]}"}


def publish_timing_sync(
    feedpak: Path,
    *,
    output: Path | None = None,
    joins: list[float] | None = None,
    expected_sha256: str | None = None,
) -> dict[str, Any]:
    """Publish an advisory report after a validated export without changing it."""
    result = check_timing_sync(
        feedpak, joins=joins, expected_sha256=expected_sha256, validated=True
    )
    target = output or feedpak.with_suffix(".timing-sync.json")
    if result.get("reason") not in {"digest_mismatch", "changed_during_check"}:
        try:
            _save(feedpak, target, result)
        except (OSError, ValueError) as exc:
            print(f"[Timing] Could not write report: {exc}")
    print(f"[Timing] {result['status']} {result.get('reason','')} | {target.name}")
    for key, part in result.get("parts", {}).items():
        overall = part["overall"]
        coverage = ""
        if part["minute_windows"]:
            coverage = (
                f" | {len(part['unresolved_minutes'])}/{part['minute_windows']}"
                " minute windows unresolved"
            )
        print(
            f"[Timing] {key} {part['status']} | overall {overall['status']} | "
            f"mix {_lag_label(overall['broadband'])}, "
            f"pitched {_lag_label(overall['pitched'])}{coverage}"
        )
    return result


def _lag_label(profile: dict[str, Any]) -> str:
    lag = profile["lag_ms"]
    return f"{lag:+d} ms" if lag is not None else f"unresolved ({profile['reason']})"


def _save(feedpak: Path, output: Path, report: dict[str, Any]) -> None:
    if output.suffix.lower() != ".json" or output.resolve() == feedpak.resolve():
        raise ValueError("Choose a separate JSON output")
    write_json_atomic(output, report, allow_nan=False, trailing_newline=True)


def main() -> int:
    """Check an existing FeedPak without changing the package or review receipts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("feedpak", type=Path)
    parser.add_argument(
        "--join",
        action="append",
        type=float,
        help="Join on the packaged clock in seconds",
    )
    parser.add_argument(
        "--output", type=Path, help="Optional JSON sidecar, defaults to stdout"
    )
    args = parser.parse_args()
    report = check_timing_sync(args.feedpak, joins=args.join)
    if args.output is not None:
        _save(args.feedpak, args.output, report)
    print(json.dumps(report, indent=2, allow_nan=False))
    return int(report["status"] == "unavailable")


if __name__ == "__main__":
    raise SystemExit(main())
