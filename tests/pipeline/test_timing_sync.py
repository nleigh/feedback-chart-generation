"""Packaged-clock timing regressions with isolated synthetic attacks."""

from __future__ import annotations

from io import BytesIO
import json
from pathlib import Path
import sys
from typing import Any
from unittest.mock import Mock
from zipfile import ZipFile

import numpy as np
import pytest
import soundfile as sf

from src.pipeline import timing_sync
from src.pipeline.stages.qa_packets import write_frontier_packet
from src.utils.hashing import file_sha256


def _package(
    root: Path,
    *,
    shift: float = 0,
    mode: str = "",
    rate: int = 12000,
    guitar: float | None = None,
    duration: float = 46.001,
) -> Path:
    path = root / "example.feedpak"
    frames = round(rate * duration)
    rng = np.random.default_rng(31)
    times = np.cumsum(rng.uniform(0.26, 0.86, int(duration * 2))) + 0.5
    if mode == "periodic":
        times = np.arange(1, duration - 1, 0.4)
    times = times[times < duration - 1]
    if mode == "sparse":
        times = times[:5]

    def sound(delay: float, *, isolated: bool = False) -> bytes:
        audio = np.zeros(frames, dtype="f")
        x = np.arange(rate // 7) / rate
        pulse = 0.5 * np.sin(2 * np.pi * 220 * x) * np.exp(-24 * x)
        for t in times:
            if mode == "silent":
                break
            if mode == "gap" and 59 <= t < 121:
                continue
            offset = delay
            if mode == "drift":
                offset += 0.005 * t
            if mode == "step" and t > 22 or mode == "local" and 60 <= t < 120:
                offset += 0.175
            if isolated and mode == "stem_step" and t > 22:
                offset += 0.175
            if mode == "conflict":
                offset += 0.14
                audio[round(t * rate)] = 1
            start = round(rate * (t + offset))
            audio[start : start + len(pulse)] += pulse
        if mode == "noise":
            audio = rng.normal(0, 0.02, frames)
        stream = BytesIO()
        sf.write(stream, np.column_stack((audio, -audio)), rate, format="WAV")
        return stream.getvalue()

    arrangement = dict(
        id="lead",
        name="Lead",
        type="lead",
        file="part.json",
        tuning=[-1] * 6,
        capo=1,
    )
    stems = [
        {"id": "other" if mode == "no_master" else "full", "file": "recording.wav"}
    ]
    chart = dict(
        notes=[dict(t=t, s=3, f=2, d=0.08) for t in times[::2]],
        chords=[
            dict(id=0, t=t, notes=[dict(s=1, f=0, d=0.08), dict(s=3, f=2, d=0.08)])
            for t in times[1::2]
        ],
        templates=[dict(frets=[-1, 0, -1, 2, -1, -1])],
    )
    with ZipFile(path, "w") as archive:
        archive.writestr("recording.wav", sound(shift))
        archive.writestr("part.json", json.dumps(chart))
        if guitar is not None:
            stems.append({"id": "guitar", "file": "isolated.wav"})
            archive.writestr("isolated.wav", sound(guitar, isolated=True))
        manifest = dict(
            title="Sync",
            artist="Fixture",
            feedpak_version="1.2.0",
            duration=duration,
            stems=stems,
            arrangements=[arrangement],
        )
        archive.writestr("manifest.json", json.dumps(manifest))
    return path


@pytest.mark.parametrize(
    ("shift", "rate", "status"),
    [(0.0, 44100, "consistent"), (0.23, 48000, "early"), (-0.165, 12000, "late")],
)
def test_both_lag_signs_and_opposite_phase(
    tmp_path: Path,
    shift: float,
    rate: int,
    status: str,
) -> None:
    package = _package(tmp_path, shift=shift, rate=rate)
    digest = file_sha256(package)
    report = timing_sync.publish_timing_sync(package)
    assert report["feedpak_sha256"] == file_sha256(package) == digest
    assert json.loads(package.with_suffix(".timing-sync.json").read_bytes()) == report
    assert report["status"] == ("review" if shift else "consistent")
    lead = report["parts"]["lead"]
    assert lead["overall"]["status"] == status
    for detector in ("broadband", "pitched"):
        assert lead["overall"][detector]["lag_ms"] == pytest.approx(
            1000 * shift, abs=10
        )
    assert all(window["status"] == status for window in lead["thirds"])
    with ZipFile(package) as archive:
        part = json.loads(archive.read("part.json"))
    assert lead["attacks"] == len(part["notes"]) + len(part["chords"])


@pytest.mark.parametrize(
    ("mode", "reason"),
    [
        ("silent", "weak"),
        ("noise", "weak"),
        ("sparse", "sparse"),
        ("periodic", "ambiguous_peak"),
    ],
)
def test_no_confident_result_for_weak_or_repeating_audio(
    tmp_path: Path, mode: str, reason: str
) -> None:
    report = timing_sync.check_timing_sync(_package(tmp_path, mode=mode))
    assert report["status"] == "inconclusive"
    for detector in ("broadband", "pitched"):
        profile = report["parts"]["lead"]["overall"][detector]
        assert profile["lag_ms"] is None
        assert profile["reason"] == reason


def test_never_uses_an_unrelated_stem_as_the_master(tmp_path: Path) -> None:
    report = timing_sync.check_timing_sync(
        _package(tmp_path, mode="no_master", guitar=0.12)
    )
    assert report["status"] == "inconclusive"
    assert report["reason"] == "no_full_mix"


def test_bass_uses_four_strings_and_the_packaged_capo(tmp_path: Path) -> None:
    package = tmp_path / "bass.feedpak"
    entry = {
        "id": "bass",
        "name": "Bass",
        "type": "bass",
        "tuning": [-2, 0, 0, 0],
        "capo": 1,
        "file": "bass.json",
    }
    with ZipFile(package, "w") as archive:
        archive.writestr("manifest.json", json.dumps({"arrangements": [entry]}))
        archive.writestr(
            "bass.json",
            json.dumps({"notes": [dict(t=1, s=0, f=0), dict(t=2, s=3, f=2)]}),
        )
    with ZipFile(package) as archive:
        times, midi = timing_sync._attacks(archive, entry)
    assert times.tolist() == [1, 2]
    assert midi.tolist() == [27, 46]


def test_invalid_manifest_returns_unavailable(tmp_path: Path) -> None:
    package = tmp_path / "malformed.feedpak"
    with ZipFile(package, "w") as archive:
        archive.writestr("manifest.yaml", "arrangements: [")
    report = timing_sync.check_timing_sync(package)
    assert report["status"] == "unavailable"
    assert "parts" not in report


def test_matching_clicks_cannot_override_displaced_pitched_attacks(
    tmp_path: Path,
) -> None:
    report = timing_sync.check_timing_sync(_package(tmp_path, mode="conflict"))
    lead = report["parts"]["lead"]
    assert report["status"] == "review"
    assert "global_conflict" in lead["issues"]
    assert lead["overall"]["pitched"]["lag_ms"] == 140


def test_isolated_stem_does_not_replace_playback_mix(tmp_path: Path) -> None:
    package = _package(tmp_path, guitar=-0.18)
    report = timing_sync.check_timing_sync(package)
    lead = report["parts"]["lead"]
    assert report["status"] == "review"
    assert lead["overall"]["status"] == "consistent"
    assert lead["stem"]["overall"]["status"] == "late"
    assert "check_guitar_stem" in lead["issues"]


def test_drift_and_splice_are_visible_even_when_global_estimate_is_ambiguous(
    tmp_path: Path,
) -> None:
    drifting = timing_sync.check_timing_sync(_package(tmp_path, mode="drift"))
    first = drifting["parts"]["lead"]
    assert first["last_minus_first_ms"] > 100
    assert "changing_lag" in first["issues"]
    stepped = timing_sync.check_timing_sync(_package(tmp_path, mode="step"), joins=[22])
    lead = stepped["parts"]["lead"]
    assert lead["joins"][0]["change_ms"] == pytest.approx(175, abs=10)
    assert "join_step" in lead["issues"]
    assert lead["overall"]["status"] == "inconclusive"
    assert stepped["status"] == "review"


def test_local_issue_survives_an_aligned_global_match(tmp_path: Path) -> None:
    package = _package(tmp_path, mode="local", duration=241)
    lead = timing_sync.check_timing_sync(package)["parts"]["lead"]
    assert lead["overall"]["status"] == "consistent"
    assert lead["status"] == "review"
    assert lead["flagged_minutes"][0]["start_s"] == 60
    assert lead["flagged_minutes"][0]["status"] == "early"


def test_changed_or_unreadable_chart_never_reuses_a_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    package = _package(tmp_path)
    sidecar = package.with_suffix(".timing-sync.json")
    report = timing_sync.publish_timing_sync(package, expected_sha256="0" * 64)
    assert report["reason"] == "digest_mismatch"
    assert not sidecar.exists()
    monkeypatch.setattr(timing_sync, "file_sha256", lambda *_: "1" * 64)
    report = timing_sync.publish_timing_sync(package)
    assert report["reason"] == "changed_during_check"
    assert not sidecar.exists()
    package.write_bytes(b"invalid")
    assert timing_sync.check_timing_sync(package)["status"] == "unavailable"


def test_existing_package_cli_and_safe_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    package = _package(tmp_path)
    target = tmp_path / "check.json"
    monkeypatch.setattr(
        sys,
        "argv",
        ["timing_sync", str(package), "--output", str(target), "--join", "20"],
    )
    assert timing_sync.main() == 0
    report: dict[str, Any] = json.loads(capsys.readouterr().out)
    assert json.loads(target.read_bytes()) == report
    assert report["parts"]["lead"]["joins"][0]["join_s"] == 20
    assert timing_sync.check_timing_sync(package, joins=[50])["status"] == "unavailable"
    digest = file_sha256(package)
    monkeypatch.setattr(
        sys, "argv", ["timing_sync", str(package), "--output", str(package)]
    )
    with pytest.raises(ValueError, match="separate JSON"):
        timing_sync.main()
    assert file_sha256(package) == digest


def test_coverage_gaps_are_visible_on_an_aligned_part(tmp_path: Path) -> None:
    package = _package(tmp_path, mode="gap", duration=239)
    result = timing_sync.check_timing_sync(package)
    lead = result["parts"]["lead"]
    assert lead["overall"]["status"] == "consistent"
    assert lead["unresolved_minutes"] == [60]
    assert result["status"] == lead["status"] == "partial"


def test_stem_only_join_fault_is_flagged(tmp_path: Path) -> None:
    package = _package(tmp_path, mode="stem_step", guitar=0)
    lead = timing_sync.check_timing_sync(package, joins=[22])["parts"]["lead"]
    assert lead["overall"]["status"] == "consistent"
    assert lead["status"] == "review"
    assert "join_step" in lead["stem"]["issues"]


def test_replaced_chart_cannot_inherit_timing_at_packet_seal(tmp_path: Path) -> None:
    package = _package(tmp_path)
    state = Mock(
        timing_sync=timing_sync.check_timing_sync(package),
        frontier_packet_path=tmp_path / "packet.json",
        frontier_packet={},
        feedpak_path=package,
        rhythm_listening={},
        keyboard_review={},
        vocal_octave_review={},
    )
    _package(tmp_path, shift=0.12)
    write_frontier_packet(state)
    packet = json.loads(state.frontier_packet_path.read_bytes())
    assert packet["feedpak_sha256"] == file_sha256(package)
    assert packet["timing_sync"] == {
        "status": "unavailable",
        "reason": "changed_before_sealing",
    }
