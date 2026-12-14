"""Partial-label training must preserve detector context without invented targets."""

from __future__ import annotations

import numpy as np
import torch

from scripts.finetune_tart_audiofret import (
    CachedAudioFretDataset,
    _align_stage1_to_gt_notes,
    _collate_audiofret,
)


class Tokenizer:
    """Minimal one-token-per-symbol encoder for inspecting loss alignment."""

    shared_token_to_id = {"<pad>": 0, "<eos>": 1}

    def build_conditioning_prefix(self, capo: int, tuning: tuple) -> list[str]:
        """Return two conditioning symbols."""
        return ["CAPO", "TUNING"]

    def encode_encoder_tokens_shared(self, tokens: list[str]) -> list[int]:
        """Encode each input symbol without dropping events."""
        return list(range(2, len(tokens) + 2))

    def encode_decoder_tokens_shared(self, tokens: list[str]) -> list[int]:
        """Encode pads as pads and known symbols as nonzero IDs."""
        return [0 if token == "<pad>" else 2 for token in tokens]


def make_song() -> dict:
    """Build four detections with one unknown target between genuine notes."""
    notes = [
        {
            "start": i * 0.2,
            "duration": 0.1,
            "pitch": 64 + i,
            "string": None if i == 1 else 1,
            "fret": None if i == 1 else i,
        }
        for i in range(5)
    ]
    mels = np.stack([np.full((4, 3), i, dtype=np.float16) for i in range(5)])
    return {
        "gt_notes": [n for n in notes if n["string"] is not None],
        "mels_gt": mels[[0, 2, 3, 4]],
        "noisy_notes": notes,
        "mels_noisy": mels,
        "ext_notes": notes,
        "mels_ext": mels,
        "capo": 0,
        "cond_tuning": (64, 59, 55, 50, 45, 40),
        "effective_open_hl": (64, 59, 55, 50, 45, 40),
    }


class TestDetectorContext:
    """Unknown events remain inputs but cannot contribute fake fingering loss."""

    def test_alignment_preserves_unmatched_and_duplicate_events(self) -> None:
        events = [
            {"onset_time": t, "offset_time": t + 0.1, "midi_note": p}
            for t, p in [(0, 64), (0.01, 64), (0.2, 66)]
        ]
        refs = [{"start": 0, "pitch": 64, "string": 2, "fret": 5}]
        result = _align_stage1_to_gt_notes(events, refs, preserve_context=True)
        assert len(result) == 3
        assert [n["string"] for n in result] == [2, None, None]
        assert result[:1] == _align_stage1_to_gt_notes(events, refs)

    def test_unknown_tokens_masked_with_audio_and_order_retained(self) -> None:
        ds = CachedAudioFretDataset(
            [make_song()], Tokenizer(), augment=False, sources=("noisy",)
        )
        item = ds[0]
        assert item["num_notes"] == 5
        assert len(item["input_ids"]) == 17
        assert item["labels"] == [2, 2, -100, -100, 2, 2, 2, 2, 2, 2, 1]
        assert item["mels"][:, 0, 0, 0].tolist() == [0, 1, 2, 3, 4]
        batch = _collate_audiofret([item], 0)
        logits = torch.zeros((11, 4), requires_grad=True)
        loss = torch.nn.functional.cross_entropy(logits, batch["labels"][0])
        loss.backward()
        assert torch.count_nonzero(logits.grad[2:4]) == 0
        assert torch.count_nonzero(logits.grad[4:]) > 0

    def test_control_filters_notes_and_mels_without_mutating_cache(self) -> None:
        song = make_song()
        ds = CachedAudioFretDataset(
            [song], Tokenizer(), augment=False, sources=("ext",), matched_only=True
        )
        assert ds[0]["num_notes"] == 4
        assert ds[0]["mels"][:, 0, 0, 0].tolist() == [0, 2, 3, 4]
        assert -100 not in ds[0]["labels"]
        assert len(song["ext_notes"]) == 5

    def test_all_unknown_context_has_no_fingering_targets(self) -> None:
        song = make_song()
        for note in song["noisy_notes"]:
            note.update(string=None, fret=None)
        ds = CachedAudioFretDataset(
            [song], Tokenizer(), augment=False, sources=("noisy",)
        )
        assert ds[0]["labels"][:-1] == [-100] * 10
        assert ds[0]["labels"][-1] == 1
