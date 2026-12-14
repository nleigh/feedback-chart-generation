"""Unit tests for scripts/finetune_muscriptor_lora.py and AudioFret external MIDI loading."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pretty_midi
import pytest
import soundfile as sf
import torch

from scripts.finetune_muscriptor_lora import (
    CHUNK_SAMPLES,
    DUAL_EVAL_INSTRUMENTS,
    DUAL_GUITAR_GROUP_TOKEN,
    LEAD_EVAL_INSTRUMENTS,
    LEAD_GROUP_TOKEN,
    GuitarCorpusMuscriptorDataset,
    collate_muscriptor_batch,
    ensure_muscriptor_importable,
    export_merged_safetensors,
)
from scripts.finetune_tart_audiofret import _load_midi_events_for_alignment
from src.training.muscriptor_lora import (
    MUSCRIPTOR_PAD_ID,
    MUSCRIPTOR_SAMPLE_RATE,
    inject_muscriptor_lora,
)


def _make_fake_corpus(tmp_path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for idx, has_rhythm in enumerate((True, False), start=1):
        song_dir = tmp_path / f"S{idx:04d}"
        song_dir.mkdir(parents=True, exist_ok=True)
        wav_path = song_dir / "guitar_16k.wav"
        dur_sec = 8.0
        t = np.linspace(
            0.0, dur_sec, int(MUSCRIPTOR_SAMPLE_RATE * dur_sec), endpoint=False
        )
        sig = (0.25 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
        sf.write(str(wav_path), sig, MUSCRIPTOR_SAMPLE_RATE, subtype="PCM_16")
        lead_notes = [
            {"start": 0.5 + 0.5 * k, "duration": 0.25, "pitch": 60 + (k % 5)}
            for k in range(10)
        ]
        rhythm_notes = (
            [
                {"start": 0.6 + 0.4 * k, "duration": 0.30, "pitch": 45 + (k % 3)}
                for k in range(12)
            ]
            if has_rhythm
            else []
        )
        ann_path = song_dir / "annotations.json"
        ann_path.write_text(
            json.dumps(
                {
                    "song_id": f"S{idx:04d}",
                    "lead_notes": lead_notes,
                    "rhythm_only_notes": rhythm_notes,
                }
            ),
            encoding="utf-8",
        )
        records.append(
            {
                "song_id": f"S{idx:04d}",
                "split": "train",
                "guitar_16k": str(wav_path),
                "annotations": str(ann_path),
            }
        )
    return records


class TestFinetuneMuscriptorLora:
    """Tests for dataset conditioning, collation, and upstream group-token parity."""

    def test_dual_and_lead_dataset_conditioning_and_collation(
        self, tmp_path: Path
    ) -> None:
        records = _make_fake_corpus(tmp_path)
        ds_dual = GuitarCorpusMuscriptorDataset(
            records,
            samples_per_epoch=4,
            role_mode="dual",
            augment=False,
            pitch_shift_semitones=0,
            deterministic_val_chunks=True,
            seed=7,
        )
        assert len(ds_dual) == 4
        items = [ds_dual[i] for i in range(len(ds_dual))]
        for item in items:
            assert item["wav"].shape == (CHUNK_SAMPLES,)
            assert item["instrument_group"] == DUAL_GUITAR_GROUP_TOKEN
            assert len(item["tokens"]) >= 2

        batch = collate_muscriptor_batch(items, initial_token_id=1394)
        assert batch["wavs"].shape == (4, CHUNK_SAMPLES)
        assert batch["input_ids"][:, 0].tolist() == [1394, 1394, 1394, 1394]
        for i, item in enumerate(items):
            toks = item["tokens"]
            assert batch["target_ids"][i, : len(toks)].tolist() == toks
            if len(toks) < batch["target_ids"].shape[1]:
                assert batch["target_ids"][i, len(toks) :].eq(MUSCRIPTOR_PAD_ID).all()

        ds_lead = GuitarCorpusMuscriptorDataset(
            records,
            samples_per_epoch=2,
            role_mode="lead_only",
            augment=False,
            pitch_shift_semitones=0,
            deterministic_val_chunks=True,
            seed=7,
        )
        assert ds_lead[0]["instrument_group"] == LEAD_GROUP_TOKEN

    def test_instrument_group_order_matches_upstream_tokenizer(self) -> None:
        try:
            pkg = ensure_muscriptor_importable()
        except ImportError:
            pytest.skip("muscriptor package not installed")
        if pkg is None:
            pytest.skip("muscriptor package not installed")
        from muscriptor.tokenizer.mt3 import instrument_group_from_names

        assert (
            instrument_group_from_names(list(DUAL_EVAL_INSTRUMENTS))
            == DUAL_GUITAR_GROUP_TOKEN
        )
        assert (
            instrument_group_from_names(list(LEAD_EVAL_INSTRUMENTS)) == LEAD_GROUP_TOKEN
        )

    def test_export_merged_safetensors_interpolates_extra_state(
        self, tmp_path: Path
    ) -> None:
        try:
            pkg = ensure_muscriptor_importable()
        except ImportError:
            pytest.skip("muscriptor package not installed")
        if pkg is None:
            pytest.skip("muscriptor package not installed")
        from safetensors.torch import load_file

        class TinyBlock(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.self_attn = torch.nn.Module()
                self.self_attn.in_proj_weight = torch.nn.Parameter(torch.zeros(12, 4))
                self.self_attn.out_proj = torch.nn.Linear(4, 4, bias=False)
                self.linear1 = torch.nn.Linear(4, 8, bias=False)
                self.linear2 = torch.nn.Linear(8, 4, bias=False)
                self.self_wav = torch.nn.Module()
                self.self_wav.output_proj = torch.nn.Linear(4, 4, bias=False)

        model = TinyBlock()
        with torch.no_grad():
            model.self_wav.output_proj.weight.fill_(1.0)
        orig_extra = {
            "self_wav.output_proj.weight": model.self_wav.output_proj.weight.clone()
        }
        inject_muscriptor_lora(model, r=2, alpha=4.0, dropout=0.0, train_mel_proj=True)
        with torch.no_grad():
            model.self_wav.output_proj.weight.fill_(3.0)

        out_path = export_merged_safetensors(
            model,
            "large",
            tmp_path / "merged",
            merge_scale=0.5,
            orig_extra_state=orig_extra,
        )
        assert out_path.is_file()
        assert (tmp_path / "merged" / "config.json").is_file()
        sd = load_file(str(out_path))
        assert torch.allclose(
            sd["self_wav.output_proj.weight"], torch.full((4, 4), 2.0)
        )
        assert not any("lora_" in k for k in sd)


class TestAudioFretExternalMidiLoader:
    """Tests for scripts/finetune_tart_audiofret.py external MIDI loading."""

    def test_load_midi_events_for_alignment_filters_drums_and_sorts(
        self, tmp_path: Path
    ) -> None:
        pm = pretty_midi.PrettyMIDI()
        gtr = pretty_midi.Instrument(program=29, is_drum=False)
        gtr.notes.append(pretty_midi.Note(velocity=100, pitch=64, start=1.0, end=1.3))
        gtr.notes.append(pretty_midi.Note(velocity=90, pitch=52, start=0.2, end=0.5))
        drums = pretty_midi.Instrument(program=0, is_drum=True)
        drums.notes.append(pretty_midi.Note(velocity=100, pitch=36, start=0.1, end=0.2))
        pm.instruments.extend([gtr, drums])
        mid_path = tmp_path / "S0001.mid"
        pm.write(str(mid_path))

        events = _load_midi_events_for_alignment(mid_path)
        assert len(events) == 2
        assert events[0]["midi_note"] == 52
        assert events[1]["midi_note"] == 64
        assert events[0]["onset_time"] < events[1]["onset_time"]
