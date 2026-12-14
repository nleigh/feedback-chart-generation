"""Unit tests for P2 features: motif unifier, boundary VLM filter, vocal F0, frontier QA."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import soundfile as sf

from src.agents.frontier_qa import (
    available_frontier_providers,
    resolve_frontier_qa_config,
)
from src.ml.lead_tab_refiner import STANDARD_OPEN_MIDI
from src.ml.motif_unifier import solve_hand_physics_bottlenecks, unify_song_motifs
from src.ml.vlm_jury_adjudicator import filter_boundary_safe_voicing
from src.ml.vocal_pitch import extract_vocal_frames


def _note(
    t: float, s: int, f: int, d: float = 0.25, **extra: object
) -> dict[str, object]:
    return {
        "t": t,
        "d": d,
        "string": s,
        "fret": f,
        "midi": STANDARD_OPEN_MIDI[s] + f,
        **extra,
    }


def test_unify_song_motifs_aligns_divergent_phrase_box() -> None:
    # Phrase 1 & 2 around fret 5 (string 2, frets 5, 7, 5, 7 -> G3, A3, G3, A3)
    # Phrase 3 same exact MIDI pitches (55, 57, 55, 57) placed at high frets on string 1 (10, 12, 10, 12)
    notes = [
        _note(0.0, 2, 5),
        _note(0.3, 2, 7),
        _note(0.6, 2, 5),
        _note(0.9, 2, 7),
        _note(3.0, 2, 5),
        _note(3.3, 2, 7),
        _note(3.6, 2, 5),
        _note(3.9, 2, 7),
        _note(6.0, 1, 10),
        _note(6.3, 1, 12),
        _note(6.6, 1, 10),
        _note(6.9, 1, 12),
    ]
    unified, stats = unify_song_motifs(notes, open_midi=STANDARD_OPEN_MIDI)
    assert stats["motif_clusters"] == 1
    assert stats["phrases_unified"] == 1
    assert [n["midi"] for n in unified] == [n["midi"] for n in notes]
    # Third phrase should now sit near fret 5-7 instead of fret 10-12
    third_frets = [int(n["fret"]) for n in unified[8:]]
    assert max(third_frets) <= 8


def test_solve_hand_physics_bottlenecks_smooths_impossible_leap() -> None:
    # Fast 0.1s leap from fret 5 (MIDI 60 on G string) to fret 17 on low E (MIDI 57) -> 120 frets/sec
    # MIDI 57 can be played at string 2 fret 7 (velocity 20 frets/sec) or string 3 fret 2!
    notes = [
        _note(0.0, 3, 5, d=0.08),
        _note(0.1, 0, 17, d=0.08),
        _note(0.2, 3, 5, d=0.08),
    ]
    smoothed, fixes = solve_hand_physics_bottlenecks(
        notes, open_midi=STANDARD_OPEN_MIDI, max_frets_per_sec=22.0
    )
    assert fixes == 1
    assert [n["midi"] for n in smoothed] == [60, 57, 60]
    assert int(smoothed[1]["fret"]) <= 8


def test_filter_boundary_safe_voicing_rejects_large_jump_and_bend_collision() -> None:
    notes = [
        _note(0.0, 3, 5, d=0.25),
        _note(0.3, 3, 7, d=0.25),
        _note(0.6, 3, 5, d=0.25),
    ]
    # Proposed window [1] jumps to fret 12 (diff 7 >= 6 within 0.30s <= 0.35s)
    proposed_jump = [_note(0.3, 2, 12, d=0.25)]
    ok, reason = filter_boundary_safe_voicing(notes, [1], proposed_jump)
    assert not ok
    assert reason == "left_boundary_jump"

    # Active bend on string 3 colliding with proposed window note on string 3
    notes_bend = [
        _note(0.0, 3, 5, d=0.45, techniques=["bend"], bnv=2),
        _note(0.3, 3, 7, d=0.25),
    ]
    ok2, reason2 = filter_boundary_safe_voicing(
        notes_bend, [1], [_note(0.3, 3, 7, d=0.25)]
    )
    assert not ok2
    assert reason2 == "left_boundary_bend_collision"

    # Safe smooth voicing passes
    ok3, reason3 = filter_boundary_safe_voicing(notes, [1], [_note(0.3, 3, 7, d=0.25)])
    assert ok3
    assert reason3 == "ok"


def test_extract_vocal_melody_handles_empty_wav_and_backend_cache(
    tmp_path: Path,
) -> None:
    empty_wav = tmp_path / "empty.wav"
    sf.write(empty_wav, np.zeros((0, 2), dtype=np.float32), 44100)
    frames = extract_vocal_frames(empty_wav, tmp_path / "work", backend="pyin")
    assert len(frames["t"]) == 0
    assert len(frames["f0"]) == 0

    worker = Path("scripts/extract_vocal_melody.py").resolve()
    res = subprocess.run(
        [
            sys.executable,
            str(worker),
            str(empty_wav),
            str(tmp_path / "out.npz"),
            "--backend",
            "auto",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0


def test_frontier_qa_config_resolution(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in ("GEMINI_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    assert available_frontier_providers() == []
    assert resolve_frontier_qa_config("auto") is None

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-openai")
    assert available_frontier_providers() == ["openai"]
    cfg = resolve_frontier_qa_config("auto")
    assert cfg is not None
    assert cfg.provider == "openai"
    assert cfg.safe_summary()["api_key_present"] is True
    assert "sk-test-openai" not in str(cfg.safe_summary())

    monkeypatch.setenv("GEMINI_API_KEY", "gm-test-key")
    cfg_auto = resolve_frontier_qa_config("auto")
    assert cfg_auto is not None
    assert cfg_auto.provider == "gemini"
