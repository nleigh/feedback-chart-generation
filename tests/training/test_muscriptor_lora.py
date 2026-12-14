"""Unit tests for MuScriptor dual-role LoRA injection, chunk tokenization, and safetensors merge."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.training.muscriptor_lora import (
    DEFAULT_LEAD_PROGRAM,
    DEFAULT_RHYTHM_PROGRAM,
    MUSCRIPTOR_EOS_ID,
    ChunkNote,
    build_dual_role_notes,
    build_mt3_vocab_index,
    encode_chunk_notes_to_tokens,
    inject_muscriptor_lora,
    merge_muscriptor_lora_to_state_dict,
)


class _DummyStreamingAttn(nn.Module):
    def __init__(self, d_model: int) -> None:
        super().__init__()
        in_proj = nn.Linear(d_model, 3 * d_model, bias=False)
        self.in_proj_weight = in_proj.weight
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, query: torch.Tensor, model_state: object = None) -> torch.Tensor:
        del model_state
        qkv = F.linear(query, self.in_proj_weight)
        q, k, v = qkv.chunk(3, dim=-1)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.out_proj(out)


class _DummyTransformerLayer(nn.Module):
    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.self_attn = _DummyStreamingAttn(d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.linear1 = nn.Linear(d_model, 4 * d_model, bias=False)
        self.linear2 = nn.Linear(4 * d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn(self.norm1(x))
        x = x + self.linear2(F.gelu(self.linear1(self.norm2(x))))
        return x


class _DummyMuscriptorModel(nn.Module):
    def __init__(self, d_model: int = 32, n_layers: int = 2) -> None:
        super().__init__()
        self.transformer = nn.Module()
        self.transformer.layers = nn.ModuleList(
            [_DummyTransformerLayer(d_model) for _ in range(n_layers)]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.transformer.layers:
            x = layer(x)
        return x


class TestMuscriptorLora:
    """Tests for MuScriptor dual-role tokenization, LoRA injection, and weight merging."""

    def test_encode_chunk_notes_emits_tie_prologue_and_sorted_events(self) -> None:
        vocab = build_mt3_vocab_index()
        inv_vocab = {idx: key for key, idx in vocab.items()}

        lead = [
            {"start": 4.5, "duration": 1.0, "pitch": 64},
            {"start": 5.2, "duration": 0.3, "pitch": 67},
        ]
        rhythm = [{"start": 5.2, "duration": 0.4, "pitch": 52}]
        notes = build_dual_role_notes(lead, rhythm, include_rhythm=True)
        tokens = encode_chunk_notes_to_tokens(notes, chunk_start=5.0, vocab_index=vocab)

        decoded = [inv_vocab[t] for t in tokens]
        tie_pos = decoded.index(("tie", 0))
        assert decoded[: tie_pos + 1] == [
            ("program", DEFAULT_LEAD_PROGRAM),
            ("pitch", 64),
            ("tie", 0),
        ]
        assert ("shift", 20) in decoded
        assert ("program", DEFAULT_RHYTHM_PROGRAM) in decoded
        assert ("pitch", 52) in decoded
        assert ("shift", 50) in decoded
        assert ("velocity", 0) in decoded
        assert tokens[-1] == MUSCRIPTOR_EOS_ID

    def test_encode_empty_chunk_emits_only_tie_and_eos(self) -> None:
        vocab = build_mt3_vocab_index()
        tokens = encode_chunk_notes_to_tokens([], chunk_start=0.0, vocab_index=vocab)
        assert tokens == [vocab[("tie", 0)], MUSCRIPTOR_EOS_ID]

    def test_lora_injection_gradients_and_exact_merge_parity(self) -> None:
        torch.manual_seed(0)
        model = _DummyMuscriptorModel(d_model=32, n_layers=2)
        base_keys = set(model.state_dict().keys())

        stats = inject_muscriptor_lora(model, r=4, alpha=8.0, dropout=0.0)
        assert stats["wrapped_layers"] == 2
        assert stats["lora_params"] == stats["trainable_params"]
        assert stats["trainable_params"] > 0

        for layer in model.transformer.layers:
            nn.init.normal_(layer.self_attn.lora_in_B, std=0.05)
            nn.init.normal_(layer.self_attn.out_proj.lora_B, std=0.05)
            nn.init.normal_(layer.linear1.lora_B, std=0.05)
            nn.init.normal_(layer.linear2.lora_B, std=0.05)

        x = torch.randn(2, 6, 32)
        out_lora = model(x)
        out_lora.sum().backward()

        assert model.transformer.layers[0].self_attn.lora_in_A.grad is not None
        assert model.transformer.layers[0].self_attn.in_proj_weight.grad is None
        assert model.transformer.layers[0].linear1.base.weight.grad is None

        merged_sd = merge_muscriptor_lora_to_state_dict(model, merge_scale=1.0)
        assert set(merged_sd.keys()) == base_keys

        fresh = _DummyMuscriptorModel(d_model=32, n_layers=2)
        fresh.load_state_dict(merged_sd, strict=True)
        with torch.no_grad():
            out_merged = fresh(x)
        assert torch.allclose(out_lora.detach(), out_merged, atol=1e-5)

    def test_chunk_note_ordering_puts_offset_before_onset_on_same_tick(self) -> None:
        vocab = build_mt3_vocab_index()
        inv_vocab = {idx: key for key, idx in vocab.items()}
        notes = [
            ChunkNote(onset=0.0, offset=0.5, pitch=60, program=29),
            ChunkNote(onset=0.5, offset=0.9, pitch=60, program=29),
        ]
        tokens = encode_chunk_notes_to_tokens(notes, chunk_start=0.0, vocab_index=vocab)
        decoded = [inv_vocab[t] for t in tokens]
        shift_50 = decoded.index(("shift", 50))
        after_50 = decoded[shift_50 + 1 : shift_50 + 6]
        assert after_50.index(("velocity", 0)) < after_50.index(("velocity", 1))
