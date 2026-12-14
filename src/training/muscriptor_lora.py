"""LoRA adapter injection, dual-role chunk tokenization, and safetensors merge for MuScriptor."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

MUSCRIPTOR_SAMPLE_RATE = 16000
MUSCRIPTOR_CHUNK_DURATION_SEC = 5.0
MUSCRIPTOR_FRAME_RATE = 100
MUSCRIPTOR_PAD_ID = 0
MUSCRIPTOR_EOS_ID = 1
MUSCRIPTOR_UNK_ID = 2
MUSCRIPTOR_ACTIVE_VOCAB_SIZE = 1393
DEFAULT_LEAD_PROGRAM = 29
DEFAULT_RHYTHM_PROGRAM = 26


@dataclass(frozen=True)
class ChunkNote:
    """Normalized note event for MuScriptor 5-second chunk tokenization."""

    onset: float
    offset: float
    pitch: int
    program: int = DEFAULT_LEAD_PROGRAM
    is_drum: bool = False


def build_mt3_vocab_index(max_shift_steps: int = 1001) -> dict[tuple[str, int], int]:
    """Construct the exact (event_type, value) -> token_id table used by MT3Tokenizer."""
    index: dict[tuple[str, int], int] = {
        ("PAD", 0): 0,
        ("EOS", 0): 1,
        ("UNK", 0): 2,
    }
    cursor = 3
    ranges = (
        ("shift", 0, int(max_shift_steps) - 1),
        ("pitch", 0, 127),
        ("velocity", 0, 1),
        ("tie", 0, 0),
        ("program", 0, 129),
        ("drum", 0, 127),
    )
    for etype, lo, hi in ranges:
        for val in range(lo, hi + 1):
            index[(etype, val)] = cursor
            cursor += 1
    return index


def build_dual_role_notes(
    lead_notes: list[dict[str, Any]],
    rhythm_only_notes: list[dict[str, Any]] | None = None,
    *,
    lead_program: int = DEFAULT_LEAD_PROGRAM,
    rhythm_program: int = DEFAULT_RHYTHM_PROGRAM,
    include_rhythm: bool = False,
    min_duration_sec: float = 0.03,
) -> list[ChunkNote]:
    """Convert corpus JSON notes into single-role or dual-program ChunkNotes.

    When ``include_rhythm=True`` (Strategy B), Lead notes map to ``lead_program``
    (default 29, distorted electric guitar) and Rhythm-only notes map to
    ``rhythm_program`` (default 26, clean electric guitar) so audible rhythm chords
    serve as positive supervision rather than unlabeled bleed.
    """
    out: list[ChunkNote] = []
    for raw in lead_notes:
        t0 = float(raw["start"])
        dur = max(float(min_duration_sec), float(raw.get("duration", min_duration_sec)))
        pitch = int(raw["pitch"])
        if 0 <= pitch <= 127:
            out.append(
                ChunkNote(
                    onset=t0,
                    offset=t0 + dur,
                    pitch=pitch,
                    program=int(lead_program),
                    is_drum=False,
                )
            )
    if include_rhythm and rhythm_only_notes:
        for raw in rhythm_only_notes:
            t0 = float(raw["start"])
            dur = max(
                float(min_duration_sec), float(raw.get("duration", min_duration_sec))
            )
            pitch = int(raw["pitch"])
            if 0 <= pitch <= 127:
                out.append(
                    ChunkNote(
                        onset=t0,
                        offset=t0 + dur,
                        pitch=pitch,
                        program=int(rhythm_program),
                        is_drum=False,
                    )
                )
    out.sort(key=lambda n: (n.onset, n.is_drum, n.program, n.pitch, n.offset))
    return out


def encode_chunk_notes_to_tokens(
    notes: list[ChunkNote],
    chunk_start: float,
    *,
    chunk_duration: float = MUSCRIPTOR_CHUNK_DURATION_SEC,
    frame_rate: int = MUSCRIPTOR_FRAME_RATE,
    vocab_index: dict[tuple[str, int], int] | None = None,
    append_eos: bool = True,
) -> list[int]:
    """Encode notes overlapping ``[chunk_start, chunk_start + chunk_duration)`` to MT3 token IDs.

    Follows MuScriptor's exact ``OpenNoteTracker`` contract:
    1. Tie prologue listing sorted ``(program, pitch)`` pairs active across ``chunk_start``,
       terminated by the ``("tie", 0)`` token.
    2. Note onsets (``velocity=1``) and offsets (``velocity=0``) inside the window sorted by
       ``(tick, is_drum, program, velocity, pitch)`` with minimal state-change tokens.
    """
    v_idx = vocab_index if vocab_index is not None else build_mt3_vocab_index()
    t0 = float(chunk_start)
    t1 = t0 + float(chunk_duration)
    max_tick = int(round(float(chunk_duration) * int(frame_rate))) - 1

    open_keys = sorted(
        {
            (int(n.program), int(n.pitch))
            for n in notes
            if (not n.is_drum) and n.onset < t0 < n.offset
        }
    )

    tokens: list[int] = []
    prog_state: int | None = None
    for prog, pitch in open_keys:
        if prog != prog_state:
            tokens.append(v_idx[("program", prog)])
            prog_state = prog
        tokens.append(v_idx[("pitch", pitch)])
    tokens.append(v_idx[("tie", 0)])

    events: list[tuple[int, bool, int, int, int]] = []
    for n in notes:
        if t0 <= n.onset < t1:
            tick = min(max_tick, max(0, int(round((n.onset - t0) * frame_rate))))
            events.append((tick, bool(n.is_drum), int(n.program), 1, int(n.pitch)))
        if (not n.is_drum) and (t0 <= n.offset < t1):
            tick = min(max_tick, max(0, int(round((n.offset - t0) * frame_rate))))
            events.append((tick, False, int(n.program), 0, int(n.pitch)))

    events.sort(key=lambda e: (e[0], e[1], e[2], e[3], e[4]))

    cur_tick = 0
    cur_prog: int | None = None
    cur_vel: int | None = None
    for tick, is_drum, prog, vel, pitch in events:
        if tick != cur_tick:
            tokens.append(v_idx[("shift", tick)])
            cur_tick = tick
        if is_drum:
            tokens.append(v_idx[("drum", pitch)])
            continue
        if prog != cur_prog:
            tokens.append(v_idx[("program", prog)])
            cur_prog = prog
        if vel != cur_vel:
            tokens.append(v_idx[("velocity", vel)])
            cur_vel = vel
        tokens.append(v_idx[("pitch", pitch)])

    if append_eos:
        tokens.append(MUSCRIPTOR_EOS_ID)
    return tokens


class LoRALinear(nn.Module):
    """Low-rank adapter wrapping a frozen ``nn.Linear`` layer with exact merge support."""

    def __init__(
        self,
        base: nn.Linear,
        *,
        r: int = 16,
        alpha: float = 32.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if r <= 0:
            raise ValueError(f"LoRA rank must be positive, got {r}")
        self.base = base
        self.r = int(r)
        self.alpha = float(alpha)
        self.scaling = self.alpha / float(self.r)
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)

        device = base.weight.device
        dtype = base.weight.dtype
        self.lora_A = nn.Parameter(
            torch.empty((self.r, base.in_features), device=device, dtype=dtype)
        )
        self.lora_B = nn.Parameter(
            torch.zeros((base.out_features, self.r), device=device, dtype=dtype)
        )
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        delta = F.linear(F.linear(self.dropout(x), self.lora_A), self.lora_B)
        return base_out + delta * self.scaling

    def merged_weight(self, merge_scale: float = 1.0) -> torch.Tensor:
        """Return ``W_base + merge_scale * (alpha / r) * (B @ A)`` in base dtype."""
        delta = (self.lora_B.float() @ self.lora_A.float()) * (
            self.scaling * float(merge_scale)
        )
        return (self.base.weight.float() + delta).to(dtype=self.base.weight.dtype)


def _attach_in_proj_lora(
    attn: nn.Module,
    *,
    r: int = 16,
    alpha: float = 32.0,
    dropout: float = 0.0,
) -> int:
    """Attach LoRA parameters directly to ``StreamingMultiheadAttention.in_proj_weight``."""
    weight: torch.Tensor = attn.in_proj_weight  # type: ignore[assignment]
    weight.requires_grad_(False)
    out_dim, in_dim = int(weight.shape[0]), int(weight.shape[1])
    scaling = float(alpha) / float(r)

    lora_a = nn.Parameter(
        torch.empty((r, in_dim), device=weight.device, dtype=weight.dtype)
    )
    lora_b = nn.Parameter(
        torch.zeros((out_dim, r), device=weight.device, dtype=weight.dtype)
    )
    nn.init.kaiming_uniform_(lora_a, a=math.sqrt(5))
    attn.register_parameter("lora_in_A", lora_a)
    attn.register_parameter("lora_in_B", lora_b)
    attn_any: Any = attn
    attn_any._lora_in_scaling = scaling
    attn_any._lora_in_dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    if not hasattr(attn, "_orig_forward_pre_lora"):
        orig_forward = attn.forward
        attn_any._orig_forward_pre_lora = orig_forward

        def _lora_attn_forward(
            query: torch.Tensor,
            model_state: Any = None,
        ) -> torch.Tensor:
            orig_w: torch.Tensor = attn_any.in_proj_weight
            lora_b_p: torch.Tensor = attn_any.lora_in_B
            lora_a_p: torch.Tensor = attn_any.lora_in_A
            scale_val = float(attn_any._lora_in_scaling)
            delta_w = (lora_b_p @ lora_a_p) * scale_val
            eff_w = orig_w + delta_w.to(dtype=orig_w.dtype)
            attn.__dict__["_parameters"]["in_proj_weight"] = eff_w
            try:
                return orig_forward(query, model_state=model_state)
            finally:
                attn.__dict__["_parameters"]["in_proj_weight"] = orig_w

        attn_any.forward = _lora_attn_forward
    return int(lora_a.numel() + lora_b.numel())


def inject_muscriptor_lora(
    model: nn.Module,
    *,
    r: int = 16,
    alpha: float = 32.0,
    dropout: float = 0.05,
    train_mel_proj: bool = False,
) -> dict[str, int]:
    """Freeze base MuScriptor weights and inject LoRA into QKV, out_proj, and FFN layers.

    Handles ``StreamingMultiheadAttention.in_proj_weight`` (a bare ``nn.Parameter``
    that standard PEFT linear matching skips) alongside ``out_proj``, ``linear1``,
    and ``linear2`` across all transformer blocks.
    """
    for param in model.parameters():
        param.requires_grad_(False)

    transformer = getattr(model, "transformer", model)
    layers = getattr(transformer, "layers", ())
    lora_params = 0
    wrapped_layers = 0

    for layer in layers:
        wrapped_layers += 1
        attn = getattr(layer, "self_attn", None)
        if attn is not None and hasattr(attn, "in_proj_weight"):
            lora_params += _attach_in_proj_lora(attn, r=r, alpha=alpha, dropout=dropout)
            if isinstance(getattr(attn, "out_proj", None), nn.Linear):
                attn.out_proj = LoRALinear(
                    attn.out_proj, r=r, alpha=alpha, dropout=dropout
                )
                lora_params += int(
                    attn.out_proj.lora_A.numel() + attn.out_proj.lora_B.numel()
                )
        for ffn_name in ("linear1", "linear2"):
            sub = getattr(layer, ffn_name, None)
            if isinstance(sub, nn.Linear):
                wrapped = LoRALinear(sub, r=r, alpha=alpha, dropout=dropout)
                setattr(layer, ffn_name, wrapped)
                lora_params += int(wrapped.lora_A.numel() + wrapped.lora_B.numel())

    mel_proj_params = 0
    if train_mel_proj and hasattr(model, "condition_provider"):
        conds = getattr(model.condition_provider, "conditioners", None)
        if conds is not None and "self_wav" in conds:
            out_proj = getattr(conds["self_wav"], "output_proj", None)
            if out_proj is not None:
                for param in out_proj.parameters():
                    param.requires_grad_(True)
                    mel_proj_params += int(param.numel())

    total_params = sum(int(p.numel()) for p in model.parameters())
    trainable_params = sum(
        int(p.numel()) for p in model.parameters() if p.requires_grad
    )
    return {
        "wrapped_layers": wrapped_layers,
        "lora_params": lora_params,
        "mel_proj_params": mel_proj_params,
        "trainable_params": trainable_params,
        "total_params": total_params,
    }


def merge_muscriptor_lora_to_state_dict(
    model: nn.Module,
    *,
    merge_scale: float = 1.0,
) -> dict[str, torch.Tensor]:
    """Merge all LoRA adapters into a clean base-compatible state dict for safetensors export.

    Supports WiSE-FT style interpolation via ``merge_scale`` (e.g. ``0.5``, ``0.75``,
    ``1.0``), returning weights with exact upstream MuScriptor key names and zero
    inference overhead.
    """
    merged: dict[str, torch.Tensor] = {}
    raw_sd = model.state_dict()
    skip_keys: set[str] = set()

    for module_name, module in model.named_modules():
        prefix = f"{module_name}." if module_name else ""
        if isinstance(module, LoRALinear):
            merged[f"{prefix}weight"] = (
                module.merged_weight(merge_scale=merge_scale).detach().cpu()
            )
            if module.base.bias is not None:
                merged[f"{prefix}bias"] = module.base.bias.detach().cpu().clone()
            skip_keys.update(
                {
                    f"{prefix}base.weight",
                    f"{prefix}base.bias",
                    f"{prefix}lora_A",
                    f"{prefix}lora_B",
                }
            )
        elif hasattr(module, "lora_in_A") and hasattr(module, "lora_in_B"):
            orig_w = module.in_proj_weight
            scaling = float(getattr(module, "_lora_in_scaling", 1.0)) * float(
                merge_scale
            )
            delta = (module.lora_in_B.float() @ module.lora_in_A.float()) * scaling
            merged[f"{prefix}in_proj_weight"] = (
                (orig_w.float() + delta).to(dtype=orig_w.dtype).detach().cpu()
            )
            skip_keys.update(
                {
                    f"{prefix}in_proj_weight",
                    f"{prefix}lora_in_A",
                    f"{prefix}lora_in_B",
                }
            )

    for key, tensor in raw_sd.items():
        if key in skip_keys or key in merged:
            continue
        merged[key] = tensor.detach().cpu().clone()
    return merged
