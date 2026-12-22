"""Regression tests for the two-week commit audit remediation fixes."""

from __future__ import annotations

import json
import random
from pathlib import Path
from unittest.mock import MagicMock, patch
import zipfile

import numpy as np
import pytest
import soundfile as sf
import yaml

from src.formatting.gp5_exporter import export_gp5
from src.formatting.manifest_builder import build_manifest
from src.ml.tab_note_utils import write_validated_feedpak
from src.ml.temporal_technique_head import (
    TemporalGuitarTechniqueHead,
    save_temporal_technique_head,
)
from src.orchestration import windows_command
from src.studio.chart_studio import (
    BASS_STANDARD_OPEN_MIDI,
    StudioEditRequest,
    StudioExportRequest,
    StudioQARequest,
    apply_studio_edit,
    build_studio_qa_plan,
    export_studio_feedpak,
    load_studio_chart,
)
from src.training.trainers.stage1 import _apply_guitar_waveform_aug
from src.training.stem_window_dataset import LazyGuitarStemChunkDataset
from src.training.trainers.muscriptor import (
    _apply_waveform_aug,
    ensure_muscriptor_importable,
)


def test_c01_and_m09_build_manifest_four_string_bass_and_unicode() -> None:
    """C-01 & M-09: Bass manifests default to 4-string tuning and preserve Unicode."""
    shared_section = [{"name": "Intro", "time": 0.0}]
    raw = build_manifest(
        {
            "title": "Café Nocturne",
            "artist": "Zoë",
            "duration": 12.0,
            "arrangements": [{"name": "Bass", "file": "arrangements/bass.json"}],
            "stems": [{"id": "full", "file": "stems/full.ogg", "default": True}],
            "sections": shared_section,
        }
    )
    assert "Café Nocturne" in raw
    assert "Zoë" in raw
    assert "&id" not in raw
    parsed = yaml.safe_load(raw)
    assert parsed["arrangements"][0]["type"] == "bass"
    assert parsed["arrangements"][0]["tuning"] == [0, 0, 0, 0]


def test_c01_studio_four_string_drop_d_bass_roundtrip(tmp_path: Path) -> None:
    """C-01: 4-string Drop-D Bass loads, edits, QAs, and exports validly in Studio."""
    pak = tmp_path / "bass_drop_d.feedpak"
    drop_d_bass = [-2, 0, 0, 0]
    expected_open = [26, 33, 38, 43]
    beats = [{"time": round(i * 0.5, 4), "measure": (i // 4) + 1} for i in range(8)]
    bass_payload = {
        "name": "Bass",
        "tuning": drop_d_bass,
        "capo": 0,
        "notes": [
            {"t": 0.5, "dur": 0.4, "s": 0, "f": 0, "noteName": "D1"},
            {"t": 1.0, "dur": 0.4, "s": 3, "f": 2, "noteName": "A2"},
        ],
        "beats": beats,
    }
    manifest = {
        "format_version": "2.0",
        "title": "Drop D Bass Test",
        "artist": "Test Artist",
        "duration": 4.0,
        "arrangements": [
            {
                "id": "bass",
                "name": "Bass",
                "type": "bass",
                "file": "arrangements/bass.json",
                "tuning": drop_d_bass,
                "capo": 0,
            }
        ],
        "stems": [{"id": "full", "file": "stems/full.ogg", "default": True}],
    }
    ogg_path = tmp_path / "full.ogg"
    sf.write(ogg_path, np.zeros((44100 * 4, 2), dtype=np.float32), 44100, format="OGG")
    write_validated_feedpak(
        pak,
        manifest,
        {"arrangements/bass.json": bass_payload},
        stem_files={"stems/full.ogg": ogg_path},
    )
    from src.studio.chart_studio import discover_studio_charts

    discovered = discover_studio_charts([tmp_path])
    chart_id = discovered[0]["chart_id"]
    loaded = load_studio_chart(chart_id, [tmp_path], arrangement_id="bass")
    assert loaded["tuning_offsets"] == drop_d_bass
    assert loaded["open_midi"] == expected_open
    assert loaded["notes"][0]["midi"] == 26
    assert loaded["notes"][1]["midi"] == 45

    qa = build_studio_qa_plan(
        StudioQARequest(
            qa_mode="none",
            notes=loaded["notes"],
            open_midi=expected_open,
        )
    )
    assert qa["qa_mode"] == "none"

    edit_res = apply_studio_edit(
        StudioEditRequest(
            action="set_layer",
            notes=loaded["notes"],
            open_midi=expected_open,
            note_ids=[loaded["notes"][0]["id"]],
            layer="loop_build_bass",
            arrangement_id="bass",
        )
    )
    assert edit_res["notes"][0]["midi"] == 26

    assert list(BASS_STANDARD_OPEN_MIDI) == [28, 33, 38, 43]

    out_dir = tmp_path / "exported"
    export_studio_feedpak(
        chart_id,
        StudioExportRequest(
            source_sha256=loaded["source_sha256"],
            notes=loaded["notes"],
            beats=loaded["beats"],
            arrangement_id="bass",
            arrangement_name="Bass (Studio)",
            open_midi=expected_open,
            capo=0,
            qa_mode="none",
        ),
        [tmp_path],
        export_dir=out_dir,
    )
    out_pak = next(out_dir.glob("*.feedpak"))
    assert out_pak.is_file()
    with zipfile.ZipFile(out_pak) as zf:
        out_manifest = yaml.safe_load(zf.read("manifest.yaml").decode("utf-8"))
        assert out_manifest["arrangements"][0]["type"] == "bass"
        assert out_manifest["arrangements"][0]["tuning"] == drop_d_bass


def test_c03_right_edge_lead_sustain_keeps_mask_and_carried_in_guards_onset(
    tmp_path: Path,
) -> None:
    """C-03: In-window Lead notes crossing stop stay unmasked; carried-in notes mask onset."""
    audio = tmp_path / "window.wav"
    sf.write(audio, np.zeros(32000), 16000)
    dataset = LazyGuitarStemChunkDataset([], window_sec=1.0)
    lead = [
        {"start": 0.48, "duration": 0.04, "pitch": 60},
        {"start": 1.2, "duration": 0.6, "pitch": 62},
    ]
    dataset.songs = [(audio, 2.0, lead, [])]
    dataset.windows = [(0, 8000)]
    sample = dataset[0]
    mask = sample["mask_roll"]
    assert sample["lead_notes"][0].get("carried_in") is True
    assert mask[:5, 60 - 21].max() == 0.0
    assert sample["lead_notes"][1].get("carried_in") is None
    assert mask[70:100, 62 - 21].min() == 1.0


def test_c04_posix_command_poll_falls_back_when_waitid_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """C-04: _PosixCommand.poll() works on macOS/Darwin where os.waitid is absent."""
    fake_proc = MagicMock()
    fake_proc.pid = 4242
    fake_proc.poll.return_value = 0
    monkeypatch.delattr(windows_command.os, "waitid", raising=False)
    with patch.object(windows_command.subprocess, "Popen", return_value=fake_proc):
        cmd = windows_command._PosixCommand(["echo", "hi"])
        assert cmd.poll() == 0
        fake_proc.poll.assert_called_once()


def test_h01_ensure_muscriptor_importable_returns_none_when_missing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """H-01: ensure_muscriptor_importable returns None by default when unavailable."""
    monkeypatch.setenv("UV_CACHE_DIR", str(tmp_path / "empty_uv"))
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "empty_home")
    with patch.dict("sys.modules", {"muscriptor": None}):
        assert ensure_muscriptor_importable() is None
        with pytest.raises(ImportError):
            ensure_muscriptor_importable(strict=True)


def test_h03_gp5_exporter_flattens_packaged_chords_and_compact_techniques(
    tmp_path: Path,
) -> None:
    """H-03: GP5 export reads packaged chords[] and compact technique flags."""
    arr = {
        "name": "Lead",
        "role": "lead",
        "notes": [
            {"t": 0.0, "dur": 0.5, "s": 0, "f": 5, "pm": True},
        ],
        "templates": [{"name": "E5", "frets": [0, 2, -1, -1, -1, -1]}],
        "chords": [
            {
                "id": 0,
                "t": 1.0,
                "dur": 0.5,
                "notes": [
                    {"s": 0, "f": 0, "vb": True},
                    {"s": 1, "f": 2},
                ],
            }
        ],
    }
    out = tmp_path / "chords.gp5"
    res = export_gp5(out, [arr], title="Chord Test", artist="Tester", bpm=120.0)
    assert res["notes"] == 3
    assert res["dropped_notes"] == 0


def test_m02_temporal_head_sanitizes_nan_and_saves_atomically(tmp_path: Path) -> None:
    """M-02: save_temporal_technique_head sanitizes NaN to null in strict JSON metadata."""
    import torch

    head = TemporalGuitarTechniqueHead()
    out = tmp_path / "head.pt"
    saved = save_temporal_technique_head(
        out,
        head,
        training_summary={"class_metrics": {"bend": {"f1": float("nan")}}},
    )
    assert saved.is_file()
    raw_meta = torch.load(saved, map_location="cpu", weights_only=True)["metadata"]
    assert "NaN" not in raw_meta["training_summary"]
    parsed = json.loads(raw_meta["training_summary"])
    assert parsed["class_metrics"]["bend"]["f1"] is None
    original = saved.read_bytes()
    with patch.object(torch, "save", side_effect=OSError("disk full")), pytest.raises(
        OSError, match="disk full"
    ):
        save_temporal_technique_head(out, head)
    assert saved.read_bytes() == original
    assert list(tmp_path.iterdir()) == [saved]


def test_qa_rejects_partial_guitar_tuning() -> None:
    with pytest.raises(ValueError, match="four or six"):
        StudioQARequest(open_midi=[40, 45, 50, 55, 59])


def test_l02_seeded_waveform_augmentations_are_deterministic() -> None:
    """L-02: Waveform augmentations use the caller's rng instead of global np.random."""
    wave = np.linspace(-0.5, 0.5, 1600, dtype=np.float32)
    a1 = _apply_waveform_aug(wave, random.Random(12345))
    a2 = _apply_waveform_aug(wave, random.Random(12345))
    np.testing.assert_array_equal(a1, a2)

    b1 = _apply_guitar_waveform_aug(wave, random.Random(67890))
    b2 = _apply_guitar_waveform_aug(wave, random.Random(67890))
    np.testing.assert_array_equal(b1, b2)


@pytest.mark.parametrize(
    ("count", "key", "string"),
    [(4, "string", 4), (4, "s", -1), (6, "s", 6), (6, "string", -1)],
)
def test_export_rejects_out_of_range_strings(count: int, key: str, string: int) -> None:
    from src.models.tuning import base_open_midi
    from src.studio.chart_studio import _validated_export_notes

    with pytest.raises(ValueError, match="out of range"):
        _validated_export_notes(
            [{"id": "bad", "t": 0.5, "d": 0.4, key: string, "fret": 0}],
            base_open_midi(count),
        )


def test_shared_open_pitches_and_slide_to_open_string() -> None:
    from src.models.tuning import base_open_midi, resolve_open_midi
    from src.models.chord_events import flatten_chord_notes
    from src.ml.chord_playability import _opened
    from src.studio.chart_studio import _validated_export_notes

    assert resolve_open_midi(None, is_bass=True) == ([0] * 4, [28, 33, 38, 43])
    assert resolve_open_midi(None, 2) == ([0] * 6, [42, 47, 52, 57, 61, 66])
    with pytest.raises(ValueError, match="four or six"):
        base_open_midi(5)
    offsets, opened = resolve_open_midi([-2, 0, 0, 0], 1)
    assert opened == [27, 34, 39, 44]
    assert _opened({"tuning": offsets, "capo": 1}) == tuple(opened)
    chord = {
        "templates": [{"frets": [2, 2, -1, -1, -1, -1]}],
        "chords": [
            {
                "t": 1.0,
                "id": 0,
                "notes": [{"s": 0, "f": 2, "sl": 0}, {"s": 1, "f": 2, "vb": True}],
            }
        ],
    }
    first, second = _validated_export_notes(flatten_chord_notes(chord), opened)
    assert first["t"] == second["t"] == 1.0
    assert first["midi"] == 29
    assert first["slide_to_fret"] == 0
    assert "slide" in first["techniques"]
    assert "vibrato" in second["techniques"]
