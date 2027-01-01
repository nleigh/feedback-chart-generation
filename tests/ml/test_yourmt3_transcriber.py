"""Unit tests for the YourMT3+ neural transcriber wrapper and transformers 5.x shim."""

from __future__ import annotations

import os
from pathlib import Path
import sys
from unittest.mock import MagicMock, patch

import mido
import numpy as np
import pytest

from src.ml.yourmt3_transcriber import (
    _deduplicate_yourmt3_notes,
    _install_yourmt3_transformers_compat,
    discover_yourmt3_checkpoint,
    transcribe_guitar_with_yourmt3,
    yourmt3_notes_to_candidates,
)


def test_adapter_rejects_replaced_and_unstable_weights(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Never reuse an adapter after a same-size checkpoint replacement."""
    from src.ml import yourmt3_transcriber as ymt

    checkpoint = tmp_path / "test.ckpt"
    checkpoint.write_bytes(b"one")
    original = checkpoint.stat()
    monkeypatch.setattr(ymt, "_ADAPTER_CACHE", {})
    monkeypatch.setattr(ymt, "_install_yourmt3_transformers_compat", MagicMock())
    monkeypatch.setattr(ymt, "_patch_yourmt3_t5_attention_blocks", MagicMock())
    module = MagicMock()
    monkeypatch.setitem(sys.modules, "mt3_infer.adapters.yourmt3", module)
    unstable = MagicMock()
    unstable.load_model.side_effect = lambda **kw: checkpoint.write_bytes(b"new")
    module.YourMT3Adapter.side_effect = [
        MagicMock(),
        MagicMock(),
        unstable,
        MagicMock(),
    ]
    first = ymt.load_yourmt3_adapter(checkpoint, device="cpu")
    assert ymt.load_yourmt3_adapter(checkpoint, device="cpu") is first
    checkpoint.write_bytes(b"two")
    os.utime(checkpoint, ns=(original.st_atime_ns, original.st_mtime_ns))
    assert ymt.load_yourmt3_adapter(checkpoint, device="cpu") is not first
    checkpoint.write_bytes(b"bad")
    with pytest.raises(ValueError, match="checkpoint changed"):
        ymt.load_yourmt3_adapter(checkpoint, device="cpu")
    assert not ymt._ADAPTER_CACHE
    assert ymt.load_yourmt3_adapter(checkpoint, device="cpu") is not unstable


def _make_sample_midi() -> mido.MidiFile:
    midi = mido.MidiFile(ticks_per_beat=480)

    clean = mido.MidiTrack()
    clean.append(mido.MetaMessage("track_name", name="Guitar (clean)", time=0))
    clean.append(mido.Message("program_change", program=24, channel=0, time=0))
    clean.append(mido.Message("note_on", note=52, velocity=96, channel=0, time=480))
    clean.append(mido.Message("note_off", note=52, velocity=0, channel=0, time=240))
    midi.tracks.append(clean)

    dist = mido.MidiTrack()
    dist.append(mido.MetaMessage("track_name", name="Guitar (distortion)", time=0))
    dist.append(mido.Message("program_change", program=30, channel=1, time=0))
    dist.append(mido.Message("note_on", note=52, velocity=110, channel=1, time=485))
    dist.append(mido.Message("note_off", note=52, velocity=0, channel=1, time=300))
    dist.append(mido.Message("note_on", note=59, velocity=100, channel=1, time=180))
    dist.append(mido.Message("note_off", note=59, velocity=0, channel=1, time=240))
    midi.tracks.append(dist)

    drums = mido.MidiTrack()
    drums.append(mido.MetaMessage("track_name", name="Drums", time=0))
    drums.append(mido.Message("note_on", note=36, velocity=100, channel=9, time=480))
    drums.append(mido.Message("note_off", note=36, velocity=0, channel=9, time=120))
    midi.tracks.append(drums)

    strings = mido.MidiTrack()
    strings.append(mido.MetaMessage("track_name", name="Strings", time=0))
    strings.append(mido.Message("program_change", program=48, channel=2, time=0))
    strings.append(mido.Message("note_on", note=64, velocity=85, channel=2, time=960))
    strings.append(mido.Message("note_off", note=64, velocity=0, channel=2, time=240))
    midi.tracks.append(strings)

    return midi


class TestYourMT3Transcriber:
    """Validate checkpoint discovery, compat shims, deduplication, and transcription."""

    def test_discover_yourmt3_checkpoint_prefers_moe(self, tmp_path: Path) -> None:
        base_ckpt = tmp_path / "ymt3_base" / "model.ckpt"
        moe_ckpt = tmp_path / "yptf_moe_nops" / "last.ckpt"
        base_ckpt.parent.mkdir(parents=True)
        moe_ckpt.parent.mkdir(parents=True)
        base_ckpt.write_bytes(b"base")
        moe_ckpt.write_bytes(b"moe")

        found = discover_yourmt3_checkpoint(search_dirs=(tmp_path,))
        assert found == moe_ckpt
        assert discover_yourmt3_checkpoint(search_dirs=(tmp_path / "missing",)) is None

    def test_install_transformers_compat_populates_legacy_symbols(self) -> None:
        _install_yourmt3_transformers_compat()
        assert "transformers.utils.model_parallel_utils" in sys.modules
        mp_mod = sys.modules["transformers.utils.model_parallel_utils"]
        assert hasattr(mp_mod, "assert_device_map")
        assert mp_mod.get_device_map(4, [0]) == {0: [0, 1, 2, 3]}

        import transformers.pytorch_utils as pytorch_utils
        from transformers.modeling_utils import PreTrainedModel

        assert hasattr(pytorch_utils, "find_pruneable_heads_and_indices")
        assert hasattr(pytorch_utils, "prune_linear_layer")
        assert hasattr(PreTrainedModel, "get_head_mask")

    def test_deduplicate_and_candidate_conversion(self) -> None:
        raw = [
            {
                "t": 1.000,
                "d": 0.20,
                "midi": 55,
                "strength": 0.65,
                "program": 48,
                "instrument_name": "Strings",
            },
            {
                "t": 1.015,
                "d": 0.35,
                "midi": 55,
                "strength": 0.85,
                "program": 30,
                "instrument_name": "Guitar (distortion)",
            },
            {
                "t": 1.500,
                "d": 0.25,
                "midi": 60,
                "strength": 0.72,
                "program": 48,
                "instrument_name": "Strings",
            },
        ]
        deduped = _deduplicate_yourmt3_notes(raw)
        assert len(deduped) == 2
        assert deduped[0]["program"] == 30
        assert deduped[0]["d"] == 0.35

        all_cands = yourmt3_notes_to_candidates(deduped, guitar_programs_only=False)
        gtr_cands = yourmt3_notes_to_candidates(deduped, guitar_programs_only=True)
        assert len(all_cands) == 2
        assert len(gtr_cands) == 1
        assert gtr_cands[0][2] == 55

    def test_transcribe_guitar_with_yourmt3_filters_drums_and_deduplicates(
        self,
    ) -> None:
        sr = 22050
        t = np.arange(sr * 2, dtype=np.float32) / float(sr)
        wave = 0.2 * np.sin(2.0 * np.pi * 164.81 * t)
        anti_phase = np.stack([wave, -wave], axis=-1)

        fake_adapter = MagicMock()
        fake_adapter.transcribe.return_value = _make_sample_midi()

        with patch(
            "src.ml.yourmt3_transcriber.load_yourmt3_adapter",
            return_value=fake_adapter,
        ):
            notes_all, meta = transcribe_guitar_with_yourmt3(
                anti_phase,
                sample_rate=sr,
                origin_sec=10.0,
                guitar_programs_only=False,
            )
            notes_gtr, _ = transcribe_guitar_with_yourmt3(
                anti_phase,
                sample_rate=sr,
                origin_sec=10.0,
                guitar_programs_only=True,
            )

        assert meta["mono_report"]["mode"] == "polarity_inverted_sum"
        assert len(notes_all) == 3
        assert len(notes_gtr) == 2
        assert all(n["t"] >= 10.0 for n in notes_all)
        assert {n["midi"] for n in notes_gtr} == {52, 59}
        assert {n["midi"] for n in notes_all} == {52, 59, 64}
