"""Fine-tune MuScriptor (1.3B / 307M) via Dual-Program guitar corpus LoRA with zero-overhead safetensors merge."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import random
import shutil
import sys
import time
from fractions import Fraction
from pathlib import Path
from typing import Any

from src.training.random_state import capture_training_rng, restore_training_rng
from src.training.corpus_schema import sha256
from src.training.epoch_checkpoint import (
    BestCheckpoint,
    load_resume_state,
    fitting_identity,
)
from src.training.stem_window_dataset import read_stem
import numpy as np
import torch
import torch.nn.functional as F
from scipy.signal import resample_poly
from torch.utils.checkpoint import checkpoint as grad_checkpoint
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import resolve_models_dir  # noqa: E402
from src.ml.tab_note_utils import match_notes_f1  # noqa: E402
from src.training.muscriptor_lora import (  # noqa: E402
    DEFAULT_LEAD_PROGRAM,
    DEFAULT_RHYTHM_PROGRAM,
    MUSCRIPTOR_ACTIVE_VOCAB_SIZE,
    MUSCRIPTOR_CHUNK_DURATION_SEC,
    MUSCRIPTOR_FRAME_RATE,
    MUSCRIPTOR_PAD_ID,
    MUSCRIPTOR_SAMPLE_RATE,
    build_dual_role_notes,
    build_mt3_vocab_index,
    encode_chunk_notes_to_tokens,
    inject_muscriptor_lora,
    merge_muscriptor_lora_to_state_dict,
)
from src.training.runner import (  # noqa: E402
    ManagedTrainingSession,
)
from src.training.runner import (  # noqa: E402
    save_checkpoint_atomic as _torch_save_atomic,
)
from src.training.runner import seed_training, training_checkpoints  # noqa: E402
from src.training.runner import (  # noqa: E402
    write_json_atomic as _write_json_atomic,
)
from src.training.stem_window_dataset import (  # noqa: E402
    load_song_labels,
)
from src.training.stem_window_dataset import (  # noqa: E402
    read_mono_window as _read_mono_wav_slice,
)

DEFAULT_CORPUS_DIR = REPO_ROOT / "scratch" / "tart-corpus"
DEFAULT_OUT_DIR = resolve_models_dir() / "muscriptor-finetuned" / "v3_1200"
CHUNK_SAMPLES = int(MUSCRIPTOR_SAMPLE_RATE * MUSCRIPTOR_CHUNK_DURATION_SEC)
LEAD_GROUP_TOKEN = "6"
DUAL_GUITAR_GROUP_TOKEN = "5 6"
LEAD_EVAL_INSTRUMENTS: tuple[str, ...] = ("distorted_electric_guitar",)
DUAL_EVAL_INSTRUMENTS: tuple[str, ...] = (
    "clean_electric_guitar",
    "distorted_electric_guitar",
)


def ensure_muscriptor_importable(*, strict: bool = False) -> Path | None:
    """Ensure the `muscriptor` package is importable, discovering local uv cache if needed."""
    try:
        import muscriptor  # noqa: F401

        return Path(muscriptor.__file__).resolve().parent
    except ImportError:
        pass

    candidates: list[Path] = []
    uv_env = os.environ.get("UV_CACHE_DIR")
    if uv_env:
        candidates.append(Path(uv_env) / "archive-v0")
    candidates.extend(
        [
            Path.home() / "AppData" / "Local" / "uv" / "cache" / "archive-v0",
            Path.home() / ".cache" / "uv" / "archive-v0",
        ]
    )
    for root in candidates:
        if not root.is_dir():
            continue
        for hit in sorted(
            root.glob("*/Lib/site-packages/muscriptor/transcription_model.py")
        ):
            site_dir = str(hit.parents[1])
            if site_dir not in sys.path:
                sys.path.append(site_dir)
            import muscriptor  # noqa: F401

            return hit.parent
        for hit in sorted(
            root.glob("*/lib/python*/site-packages/muscriptor/transcription_model.py")
        ):
            site_dir = str(hit.parents[1])
            if site_dir not in sys.path:
                sys.path.append(site_dir)
            import muscriptor  # noqa: F401

            return hit.parent
    if strict:
        raise ImportError(
            "Could not import `muscriptor`. Install or prime cache with `uvx --torch-backend=cu128 muscriptor --help`."
        )
    return None


def _apply_waveform_aug(wave: np.ndarray, rng: random.Random) -> np.ndarray:
    y = wave.astype(np.float32, copy=True)
    if rng.random() < 0.80:
        gain_db = rng.uniform(-7.0, 3.5)
        y *= float(10.0 ** (gain_db / 20.0))
    if rng.random() < 0.45:
        alpha = rng.uniform(-0.30, 0.30)
        shifted = np.empty_like(y)
        shifted[0] = y[0]
        shifted[1:] = y[:-1]
        y = y - alpha * shifted
    if rng.random() < 0.25:
        noise_db = rng.uniform(-54.0, -42.0)
        np_rng = np.random.default_rng(rng.getrandbits(64))
        y += np_rng.normal(0.0, float(10.0 ** (noise_db / 20.0)), size=y.shape).astype(
            np.float32
        )
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    if peak > 0.99:
        y *= 0.99 / peak
    return y


def _extract_shifted_5s_chunk(
    wav_path: str,
    start_sec: float,
    lead_notes: list[dict[str, Any]],
    rhythm_notes: list[dict[str, Any]],
    semitones: int,
    stem_sha256: str | None = None,
) -> tuple[np.ndarray, list[dict[str, Any]], list[dict[str, Any]]]:
    s0 = max(0, int(round(start_sec * MUSCRIPTOR_SAMPLE_RATE)))
    exact_start = s0 / float(MUSCRIPTOR_SAMPLE_RATE)
    if semitones == 0:
        seg = _read_mono_wav_slice(wav_path, s0, CHUNK_SAMPLES, expected=stem_sha256)
        actual_rate = 1.0
    else:
        frac = Fraction(2.0 ** (float(semitones) / 12.0)).limit_denominator(200)
        up, down = int(frac.denominator), int(frac.numerator)
        actual_rate = float(down) / float(up)
        src_samples = max(1, int(round(CHUNK_SAMPLES * actual_rate)))
        raw = _read_mono_wav_slice(wav_path, s0, src_samples, expected=stem_sha256)
        shifted = resample_poly(raw, up, down).astype(np.float32, copy=False)
        if len(shifted) < CHUNK_SAMPLES:
            seg = np.pad(shifted, (0, CHUNK_SAMPLES - len(shifted)))
        else:
            seg = shifted[:CHUNK_SAMPLES].copy()

    src_dur = MUSCRIPTOR_CHUNK_DURATION_SEC * actual_rate

    def _shift_notes(src: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for n in src:
            t0 = float(n["start"])
            dur = max(0.03, float(n.get("duration", 0.05)))
            if t0 + dur < exact_start - 0.05 or t0 > exact_start + src_dur + 0.05:
                continue
            pitch = int(n["pitch"]) + int(semitones)
            if not (21 <= pitch <= 108):
                continue
            out.append(
                {
                    "start": (t0 - exact_start) / actual_rate,
                    "duration": max(0.03, dur / actual_rate),
                    "pitch": pitch,
                }
            )
        return out

    return seg, _shift_notes(lead_notes), _shift_notes(rhythm_notes)


class GuitarCorpusMuscriptorDataset(Dataset):
    """Lazy 5-second guitar corpus guitar stem dataset for MuScriptor LoRA fine-tuning."""

    def __init__(
        self,
        records: list[dict[str, Any]],
        *,
        samples_per_epoch: int = 8000,
        role_mode: str = "dual",
        augment: bool = True,
        pitch_shift_semitones: int = 2,
        pitch_shift_prob: float = 0.5,
        uncond_drop_prob: float = 0.10,
        max_note_tokens: int = 512,
        deterministic_val_chunks: bool = False,
        seed: int = 42,
    ) -> None:
        self.samples_per_epoch = int(samples_per_epoch)
        self.role_mode = str(role_mode).strip().lower()
        self.augment = bool(augment)
        self.pitch_shift_semitones = max(0, int(pitch_shift_semitones))
        self.pitch_shift_prob = float(pitch_shift_prob)
        self.uncond_drop_prob = float(uncond_drop_prob)
        self.max_note_tokens = int(max_note_tokens)
        self.deterministic_val_chunks = bool(deterministic_val_chunks)
        self.vocab_index = build_mt3_vocab_index(1001)
        self.rng = random.Random(seed)
        self.songs: list[dict[str, Any]] = []
        self.fixed_items: list[tuple[int, float]] = []

        for rec in records:
            wav_path, dur, lead_notes, rhythm_only = load_song_labels(
                rec, MUSCRIPTOR_SAMPLE_RATE
            )
            has_rhythm = len(rhythm_only) >= 10
            active_starts = [
                max(
                    0.0,
                    min(dur - MUSCRIPTOR_CHUNK_DURATION_SEC, float(n["start"]) - 1.0),
                )
                for n in lead_notes
            ]
            self.songs.append(
                {
                    "song_id": str(rec["song_id"]),
                    "wav_path": wav_path,
                    "stem_sha256": rec.get("guitar_16k_sha256"),
                    "duration": dur,
                    "lead_notes": lead_notes,
                    "rhythm_only_notes": rhythm_only,
                    "has_rhythm": has_rhythm,
                    "active_starts": active_starts or [0.0],
                }
            )

        if self.deterministic_val_chunks and self.songs:
            val_rng = random.Random(seed)
            for s_idx, song in enumerate(self.songs):
                max_s = max(0.0, song["duration"] - MUSCRIPTOR_CHUNK_DURATION_SEC)
                if max_s <= 0.0:
                    self.fixed_items.append((s_idx, 0.0))
                    continue
                n_picks = max(
                    1, int(round(self.samples_per_epoch / max(1, len(self.songs))))
                )
                for _ in range(n_picks):
                    base = song["active_starts"][
                        val_rng.randrange(len(song["active_starts"]))
                    ]
                    t0 = max(0.0, min(max_s, base + val_rng.uniform(-1.5, 1.5)))
                    self.fixed_items.append((s_idx, t0))
            self.fixed_items = self.fixed_items[: self.samples_per_epoch]

    def __len__(self) -> int:
        if self.deterministic_val_chunks:
            return len(self.fixed_items)
        return self.samples_per_epoch

    def __getitem__(self, idx: int) -> dict[str, Any]:
        if self.deterministic_val_chunks:
            s_idx, start_t = self.fixed_items[idx]
            song = self.songs[s_idx]
            semitones = 0
        else:
            song = self.songs[self.rng.randrange(len(self.songs))]
            max_s = max(0.0, song["duration"] - MUSCRIPTOR_CHUNK_DURATION_SEC)
            if self.rng.random() < 0.88 and song["active_starts"]:
                base = song["active_starts"][
                    self.rng.randrange(len(song["active_starts"]))
                ]
                start_t = max(0.0, min(max_s, base + self.rng.uniform(-2.0, 2.0)))
            else:
                start_t = self.rng.uniform(0.0, max_s) if max_s > 0.0 else 0.0
            semitones = 0
            if (
                self.augment
                and self.pitch_shift_semitones > 0
                and self.rng.random() < self.pitch_shift_prob
            ):
                choices = [
                    k
                    for k in range(
                        -self.pitch_shift_semitones, self.pitch_shift_semitones + 1
                    )
                    if k != 0
                ]
                if choices:
                    semitones = self.rng.choice(choices)

        seg, lead_rel, rhy_rel = _extract_shifted_5s_chunk(
            song["wav_path"],
            start_t,
            song["lead_notes"],
            song["rhythm_only_notes"],
            semitones,
            song.get("stem_sha256"),
        )
        if self.augment:
            seg = _apply_waveform_aug(seg, self.rng)

        use_dual = self.role_mode == "dual" and bool(song["has_rhythm"])
        chunk_notes = build_dual_role_notes(
            lead_rel,
            rhy_rel if use_dual else None,
            lead_program=DEFAULT_LEAD_PROGRAM,
            rhythm_program=DEFAULT_RHYTHM_PROGRAM,
            include_rhythm=use_dual,
        )
        tokens = encode_chunk_notes_to_tokens(
            chunk_notes,
            chunk_start=0.0,
            chunk_duration=MUSCRIPTOR_CHUNK_DURATION_SEC,
            frame_rate=MUSCRIPTOR_FRAME_RATE,
            vocab_index=self.vocab_index,
            append_eos=True,
        )
        if len(tokens) > self.max_note_tokens:
            tokens = tokens[: self.max_note_tokens]

        if self.role_mode == "dual":
            inst_group: str | None = DUAL_GUITAR_GROUP_TOKEN
        else:
            inst_group = LEAD_GROUP_TOKEN
        if self.augment and self.rng.random() < self.uncond_drop_prob:
            inst_group = None

        return {
            "wav": torch.from_numpy(seg.astype(np.float32, copy=False)),
            "tokens": tokens,
            "instrument_group": inst_group,
        }


def collate_muscriptor_batch(
    batch: list[dict[str, Any]],
    *,
    initial_token_id: int,
) -> dict[str, Any]:
    """Collate 5s waveforms, conditioning strings, and causal input/target token tensors."""
    max_len = max(len(item["tokens"]) for item in batch)
    bsz = len(batch)
    input_ids = torch.full((bsz, max_len), MUSCRIPTOR_PAD_ID, dtype=torch.long)
    target_ids = torch.full((bsz, max_len), MUSCRIPTOR_PAD_ID, dtype=torch.long)
    wavs = torch.stack([item["wav"] for item in batch], dim=0)
    inst_groups = [item["instrument_group"] for item in batch]

    for i, item in enumerate(batch):
        toks = item["tokens"]
        L = len(toks)
        input_ids[i, 0] = int(initial_token_id)
        if L > 1:
            input_ids[i, 1:L] = torch.tensor(toks[:-1], dtype=torch.long)
        target_ids[i, :L] = torch.tensor(toks, dtype=torch.long)

    return {
        "wavs": wavs,
        "input_ids": input_ids,
        "target_ids": target_ids,
        "instrument_groups": inst_groups,
    }


def enable_transformer_gradient_checkpointing(model: torch.nn.Module) -> None:
    """Wrap StreamingTransformer.forward to checkpoint every layer during training."""
    transformer = model.transformer
    if getattr(transformer, "_gc_wrapped", False):
        return
    from muscriptor.modules.transformer import create_sin_embedding

    def _gc_forward(
        x: torch.Tensor,
        prepend_length: int = 0,
        model_state: Any = None,
    ) -> torch.Tensor:
        del prepend_length
        B, T, C = x.shape
        state = transformer.get_state(model_state)
        offsets = (
            state["offsets"]
            if state is not None
            else torch.zeros(B, dtype=torch.long, device=x.device)
        )
        positions = torch.arange(T, device=x.device).view(1, -1, 1) + offsets.view(
            -1, 1, 1
        )
        pos_emb = create_sin_embedding(
            positions, C, max_period=transformer.max_period, dtype=torch.float32
        )
        x = x + (pos_emb * (positions >= 0).float()).to(x.dtype)
        use_ckpt = bool(transformer.training and model_state is None)
        if use_ckpt and not x.requires_grad:
            x = x.detach().requires_grad_(True)
        for layer in transformer.layers:
            if use_ckpt:
                x = grad_checkpoint(layer, x, None, use_reentrant=False)
            else:
                x = layer(x, model_state=model_state)
        return x

    transformer.forward = _gc_forward  # type: ignore[method-assign]
    transformer._gc_wrapped = True


def disable_mel_conditioner_sync_logging(model: torch.nn.Module) -> None:
    """Silence per-batch CUDA synchronize + stdout timing prints inside MelSpectrogramConditioner."""
    cond_provider = getattr(model, "condition_provider", None)
    conditioners = getattr(cond_provider, "conditioners", None)
    if not conditioners or "self_wav" not in conditioners:
        return
    mel_cond = conditioners["self_wav"]
    if getattr(mel_cond, "_quiet_mel_wrapped", False):
        return
    from einops import rearrange

    def _quiet_mel_embedding(x: Any) -> torch.Tensor:
        if x.wav.shape[-1] == 1:
            return torch.zeros(x.wav.shape[0], 1, mel_cond.dim, device=mel_cond.device)
        with torch.no_grad():
            wav = x.wav
            if mel_cond.normalize_audio:
                wav = wav / (wav.abs().max(dim=-1, keepdim=True).values + 1e-8)
            mel = mel_cond.mel_spec_transform(wav)
            mel = rearrange(mel, "b 1 d t -> b t d")
            if mel_cond.fine_frame_rate_ratio > 1:
                mel = rearrange(
                    mel[:, :-1],
                    "b (t f) d -> b t (f d)",
                    f=mel_cond.fine_frame_rate_ratio,
                )
            if mel_cond.log_scale:
                mel = torch.log(mel + mel_cond.eps)
        return mel

    mel_cond._mel_embedding = _quiet_mel_embedding  # type: ignore[method-assign]
    mel_cond._quiet_mel_wrapped = True


def _build_batch_conditions(
    wavs: torch.Tensor,
    inst_groups: list[str | None],
    device: torch.device,
) -> list[Any]:
    from muscriptor.modules.conditioners import ConditioningAttributes, WavCondition

    out = []
    for i in range(wavs.shape[0]):
        w = wavs[i].to(device, non_blocking=True).view(1, 1, -1)
        length = torch.tensor([w.shape[-1]], device=device, dtype=torch.long)
        out.append(
            ConditioningAttributes(
                wav={
                    "self_wav": WavCondition(
                        wav=w,
                        length=length,
                        sample_rate=[MUSCRIPTOR_SAMPLE_RATE],
                        path=[None],
                        seek_time=[0.0],
                    )
                },
                text={"instrument_group": inst_groups[i], "dataset_name": None},
            )
        )
    return out


def _forward_ce_loss(
    lm_model: Any,
    batch: dict[str, Any],
    device: torch.device,
) -> torch.Tensor:
    conds = _build_batch_conditions(batch["wavs"], batch["instrument_groups"], device)
    tokenized = lm_model.condition_provider.tokenize(conds)
    cond_tensors = lm_model.condition_provider(tokenized)
    input_ids = batch["input_ids"].to(device, non_blocking=True)
    target_ids = batch["target_ids"].to(device, non_blocking=True)
    logits = lm_model(input_ids, cond_tensors, first_step=True, model_state=None)
    return F.cross_entropy(
        logits[:, :, :MUSCRIPTOR_ACTIVE_VOCAB_SIZE]
        .float()
        .reshape(-1, MUSCRIPTOR_ACTIVE_VOCAB_SIZE),
        target_ids.reshape(-1),
        ignore_index=MUSCRIPTOR_PAD_ID,
    )


@torch.no_grad()
def evaluate_val_ce_loss(
    lm_model: Any,
    val_loader: DataLoader,
    device: torch.device,
) -> float:
    """Compute exact teacher-forced cross-entropy loss across deterministic Val chunks."""
    lm_model.eval()
    total_loss = 0.0
    n_batches = 0
    for batch in val_loader:
        loss = _forward_ce_loss(lm_model, batch, device)
        total_loss += float(loss.item())
        n_batches += 1
    return round(total_loss / max(1, n_batches), 5)


@torch.no_grad()
def evaluate_val_decode_f1(
    tm_model: Any,
    val_songs: list[dict[str, Any]],
    *,
    max_songs: int = 16,
    decode_batch_size: int = 8,
    instruments: list[str] | None = None,
    onset_tol: float = 0.050,
) -> dict[str, float]:
    """Run fast batched greedy decoding on unseen-artist Val songs and score Lead @50ms F1."""
    from muscriptor.events import NoteEndEvent, NoteStartEvent

    tm_model._model.eval()
    subset = val_songs[: int(max_songs)] if max_songs > 0 else val_songs
    target_insts = (
        list(instruments) if instruments is not None else list(DUAL_EVAL_INSTRUMENTS)
    )
    f1s: list[float] = []
    precs: list[float] = []
    recs: list[float] = []
    all_f1s: list[float] = []

    for song in subset:
        wav, sr = read_stem(song["wav_path"], song.get("stem_sha256"))
        tensor = torch.from_numpy(wav)
        events = list(
            tm_model.transcribe(
                (tensor, int(sr)),
                use_sampling=False,
                instruments=target_insts,
                batch_size=int(decode_batch_size),
                prelude_forcing=False,
                no_eos_is_ok=True,
            )
        )
        open_lead: dict[int, Any] = {}
        open_all: dict[int, Any] = {}
        pred_lead: list[dict[str, Any]] = []
        pred_all: list[dict[str, Any]] = []
        for ev in events:
            if isinstance(ev, NoteStartEvent):
                open_all[ev.index] = ev
                if (
                    ev.instrument == "distorted_electric_guitar"
                    or len(target_insts) == 1
                ):
                    open_lead[ev.index] = ev
            elif isinstance(ev, NoteEndEvent):
                if ev.start_event_index in open_lead:
                    st = open_lead.pop(ev.start_event_index)
                    pred_lead.append(
                        {
                            "t": float(st.start_time),
                            "d": max(0.03, float(ev.end_time - st.start_time)),
                            "midi": int(st.pitch),
                        }
                    )
                if ev.start_event_index in open_all:
                    st_all = open_all.pop(ev.start_event_index)
                    pred_all.append(
                        {
                            "t": float(st_all.start_time),
                            "d": max(0.03, float(ev.end_time - st_all.start_time)),
                            "midi": int(st_all.pitch),
                        }
                    )
        ref_notes = [
            {"t": float(n["start"]), "d": float(n["duration"]), "midi": int(n["pitch"])}
            for n in song["lead_notes"]
        ]
        f1, p, r = match_notes_f1(
            pred_lead, ref_notes, onset_tol=onset_tol, require_sf=False
        )
        f1_all, _, _ = match_notes_f1(
            pred_all, ref_notes, onset_tol=onset_tol, require_sf=False
        )
        f1s.append(f1)
        precs.append(p)
        recs.append(r)
        all_f1s.append(f1_all)

    return {
        "mean_f1": round(float(np.mean(f1s)) if f1s else 0.0, 4),
        "mean_p": round(float(np.mean(precs)) if precs else 0.0, 4),
        "mean_r": round(float(np.mean(recs)) if recs else 0.0, 4),
        "all_guitar_f1": round(float(np.mean(all_f1s)) if all_f1s else 0.0, 4),
        "n_songs": len(subset),
    }


def _adapter_tensors(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {
        k: v
        for k, v in model.state_dict().items()
        if "lora_" in k or "self_wav.output_proj" in k
    }


def _extract_lora_state_dict(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in _adapter_tensors(model).items()}


def _load_lora_state_dict(
    model: torch.nn.Module, lora_sd: dict[str, torch.Tensor]
) -> None:
    cur = _adapter_tensors(model)
    if not cur or not isinstance(lora_sd, dict) or lora_sd.keys() != cur.keys():
        raise ValueError("MuScriptor adapter keys differ from the active model")
    for key, target in cur.items():
        value = lora_sd[key]
        if (
            not isinstance(value, torch.Tensor)
            or value.shape != target.shape
            or value.dtype != target.dtype
            or value.layout != torch.strided
            or not torch.isfinite(value).all()
        ):
            raise ValueError(f"Invalid MuScriptor adapter tensor: {key}")
    with torch.no_grad():
        for key, target in cur.items():
            target.copy_(lora_sd[key])


def export_merged_safetensors(
    lm_model: Any,
    model_size: str,
    out_dir: Path,
    *,
    merge_scale: float = 1.0,
    orig_extra_state: dict[str, torch.Tensor] | None = None,
    filename: str = "model.safetensors",
) -> Path:
    """Merge LoRA adapters into base weights and save HF-compatible safetensors + config.json."""
    from muscriptor.transcription_model import _CONFIGS
    from safetensors.torch import save_file

    out_dir.mkdir(parents=True, exist_ok=True)
    merged_sd = merge_muscriptor_lora_to_state_dict(lm_model, merge_scale=merge_scale)
    if orig_extra_state and float(merge_scale) < 1.0 - 1e-6:
        s = float(merge_scale)
        for key, orig_t in orig_extra_state.items():
            if key in merged_sd and merged_sd[key].shape == orig_t.shape:
                merged_sd[key] = (
                    (1.0 - s) * orig_t.float() + s * merged_sd[key].float()
                ).to(dtype=merged_sd[key].dtype)
    out_path = out_dir / filename
    tmp_path = out_path.with_suffix(".safetensors.tmp")
    save_file(merged_sd, str(tmp_path))
    os.replace(tmp_path, out_path)

    cfg = _CONFIGS.get(str(model_size).lower(), _CONFIGS["large"])
    _write_json_atomic(
        out_dir / "config.json",
        {
            "dim": cfg.dim,
            "num_heads": cfg.num_heads,
            "num_layers": cfg.num_layers,
            "card": cfg.card,
            "merge_scale": round(float(merge_scale), 3),
        },
    )
    return out_path


@torch.no_grad()
def export_corpus_lead_midis(
    weights_path: Path,
    corpus_dir: Path,
    midi_out_dir: Path,
    *,
    split: str = "train",
    decode_batch_size: int = 16,
    max_songs: int = 0,
    pause_file: Path | None = None,
    force_gpu_lock: bool = False,
) -> dict[str, Any]:
    """Batch-transcribe corpus songs with merged MuScriptor-LoRA into per-song Lead MIDIs."""
    ensure_muscriptor_importable(strict=True)
    from muscriptor.events import NoteEndEvent, NoteStartEvent
    from muscriptor.models.lm import TorchAutocast
    from muscriptor.transcription_model import TranscriptionModel
    from muscriptor.utils.midi import ExportOptions

    manifest = json.loads(
        (corpus_dir / "corpus_manifest.json").read_text(encoding="utf-8")
    )
    records = [r for r in manifest if str(r.get("split")) == split]
    if max_songs > 0:
        records = records[: int(max_songs)]
    midi_out_dir.mkdir(parents=True, exist_ok=True)

    gpu_lock = ManagedTrainingSession("muscriptor_export_midis", force=force_gpu_lock)
    gpu_lock.acquire()
    exported = 0
    skipped = 0
    paused = False
    try:
        tm = TranscriptionModel.load_model(
            weights_path=weights_path, device="cuda", dtype="bfloat16"
        )
        tm._model.autocast = TorchAutocast(
            enabled=True, device_type="cuda", dtype=torch.bfloat16
        )
        disable_mel_conditioner_sync_logging(tm._model)
        t0 = time.perf_counter()
        for idx, rec in enumerate(records, start=1):
            if pause_file is not None and pause_file.exists():
                paused = True
                break
            sid = str(rec["song_id"])
            out_mid = midi_out_dir / f"{sid}.mid"
            if out_mid.is_file() and out_mid.stat().st_size > 0:
                skipped += 1
                continue
            events = list(
                tm.transcribe(
                    str(rec["guitar_16k"]),
                    use_sampling=False,
                    instruments=list(DUAL_EVAL_INSTRUMENTS),
                    batch_size=int(decode_batch_size),
                    prelude_forcing=False,
                    no_eos_is_ok=True,
                )
            )
            lead_events = []
            lead_indices: set[int] = set()
            for ev in events:
                if (
                    isinstance(ev, NoteStartEvent)
                    and ev.instrument == "distorted_electric_guitar"
                ):
                    lead_indices.add(ev.index)
                    lead_events.append(ev)
                elif (
                    isinstance(ev, NoteEndEvent)
                    and ev.start_event_index in lead_indices
                ):
                    lead_events.append(ev)
            midi_bytes = tm.events_to_midi_bytes(
                iter(lead_events), beat_grid=None, export=ExportOptions()
            )
            tmp = out_mid.with_suffix(".mid.tmp")
            tmp.write_bytes(midi_bytes)
            os.replace(tmp, out_mid)
            exported += 1
            if idx % 25 == 0 or idx == len(records):
                print(
                    f"  [MuScriptor MIDI Export] {idx}/{len(records)} "
                    f"(new={exported}, cached={skipped}, {(time.perf_counter()-t0)/60:.1f}m)",
                    flush=True,
                )
        del tm
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    finally:
        gpu_lock.release()
    return {
        "paused": paused,
        "exported": exported,
        "skipped": skipped,
        "total": len(records),
        "midi_dir": str(midi_out_dir),
    }


def _base_digest(model: torch.nn.Module) -> str:
    """Fingerprint loaded weights in bounded memory even for remote model aliases."""
    digest = hashlib.sha256()
    for name, param in sorted(model.state_dict().items()):
        digest.update(json.dumps([name, str(param.dtype), list(param.shape)]).encode())
        digest.update(
            param.detach().cpu().contiguous().view(-1).view(torch.uint8).numpy()
        )
    return digest.hexdigest()


def train_muscriptor_lora(
    corpus_dir: Path,
    out_dir: Path,
    *,
    model_size: str = "large",
    role_mode: str = "dual",
    epochs: int = 6,
    samples_per_epoch: int = 8000,
    val_loss_chunks: int = 360,
    val_decode_songs: int = 16,
    wise_val_songs: int = 72,
    batch_size: int = 2,
    grad_accum: int = 8,
    lr: float = 1e-4,
    weight_decay: float = 0.01,
    lora_r: int = 16,
    lora_alpha: float = 32.0,
    lora_dropout: float = 0.05,
    train_mel_proj: bool = True,
    pitch_shift_semitones: int = 2,
    max_note_tokens: int = 512,
    patience: int = 3,
    seed: int = 42,
    resume: bool = False,
    pause_file: Path | None = None,
    force_gpu_lock: bool = False,
) -> dict[str, Any]:
    """Fine-tune MuScriptor with guitar corpus Dual-Program LoRA and export merged safetensors."""
    ensure_muscriptor_importable(strict=True)
    from muscriptor.models.lm import TorchAutocast
    from muscriptor.transcription_model import TranscriptionModel

    seed_training(seed, tf32=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state_path, best_adapter_path = training_checkpoints(
        "muscriptor-lora", out_dir, resume=resume
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "muscriptor_lora_summary.json"

    manifest = json.loads(
        (corpus_dir / "corpus_manifest.json").read_text(encoding="utf-8")
    )
    training_config = dict(
        corpus=fitting_identity(manifest, "guitar_16k"),
        model_size=model_size,
        role_mode=role_mode,
        epochs=epochs,
        samples_per_epoch=samples_per_epoch,
        val_loss_chunks=val_loss_chunks,
        val_decode_songs=val_decode_songs,
        wise_val_songs=wise_val_songs,
        batch_size=batch_size,
        grad_accum=grad_accum,
        lr=lr,
        weight_decay=weight_decay,
        lora_r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        train_mel_proj=train_mel_proj,
        pitch_shift_semitones=pitch_shift_semitones,
        max_note_tokens=max_note_tokens,
        patience=patience,
        seed=seed,
    )
    train_recs = [r for r in manifest if r.get("split") == "train"]
    val_recs = [r for r in manifest if r.get("split") == "val"]
    print(
        f"MuScriptor-{model_size} LoRA [{role_mode}] | train={len(train_recs)} val={len(val_recs)} "
        f"| r={lora_r} alpha={lora_alpha} lr={lr:.1e} bs={batch_size}x{grad_accum} "
        f"samples/ep={samples_per_epoch}",
        flush=True,
    )

    train_ds = GuitarCorpusMuscriptorDataset(
        train_recs,
        samples_per_epoch=samples_per_epoch,
        role_mode=role_mode,
        augment=True,
        pitch_shift_semitones=pitch_shift_semitones,
        max_note_tokens=max_note_tokens,
        seed=seed,
    )
    val_ds = GuitarCorpusMuscriptorDataset(
        val_recs,
        samples_per_epoch=val_loss_chunks,
        role_mode=role_mode,
        augment=False,
        pitch_shift_semitones=0,
        max_note_tokens=max_note_tokens,
        deterministic_val_chunks=True,
        seed=seed + 1,
    )

    gpu_lock: ManagedTrainingSession | None = None
    if device.type == "cuda":
        gpu_lock = ManagedTrainingSession(
            f"muscriptor_lora_{model_size}", force=force_gpu_lock
        )
        gpu_lock.acquire()

    tm: Any = None
    optimizer: Any = None
    scheduler: Any = None
    try:
        tm = TranscriptionModel.load_model(
            weights_path=model_size,
            device=device,
            dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
        )
        lm = tm._model
        lm.condition_provider.float()
        if device.type == "cuda":
            lm.autocast = TorchAutocast(
                enabled=True, device_type="cuda", dtype=torch.bfloat16
            )

        training_config["base"] = _base_digest(lm)
        resume_state = (
            load_resume_state(state_path, best_adapter_path, training_config)
            if resume
            else None
        )
        orig_mel_proj_state = {
            k: v.detach().cpu().clone()
            for k, v in lm.state_dict().items()
            if "self_wav.output_proj" in k
        }
        lora_stats = inject_muscriptor_lora(
            lm,
            r=lora_r,
            alpha=lora_alpha,
            dropout=lora_dropout,
            train_mel_proj=train_mel_proj,
        )
        enable_transformer_gradient_checkpointing(lm)
        disable_mel_conditioner_sync_logging(lm)
        print(f"LoRA injected: {lora_stats}", flush=True)

        eval_insts = (
            list(DUAL_EVAL_INSTRUMENTS)
            if role_mode == "dual"
            else list(LEAD_EVAL_INSTRUMENTS)
        )

        init_tok = int(lm.initial_token_id)

        def collate_fn(batch: list[dict[str, Any]]) -> dict[str, Any]:
            return collate_muscriptor_batch(batch, initial_token_id=init_tok)

        train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=0,
            collate_fn=collate_fn,
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=max(1, batch_size),
            shuffle=False,
            num_workers=0,
            collate_fn=collate_fn,
        )

        mel_params: list[torch.nn.Parameter] = []
        lora_params: list[torch.nn.Parameter] = []
        for name, param in lm.named_parameters():
            if not param.requires_grad:
                continue
            if "self_wav.output_proj" in name:
                mel_params.append(param)
            else:
                lora_params.append(param)

        param_groups = [{"params": lora_params, "lr": float(lr)}]
        if mel_params:
            param_groups.append({"params": mel_params, "lr": float(lr) * 0.3})
        optimizer = torch.optim.AdamW(
            param_groups, weight_decay=weight_decay, betas=(0.9, 0.95)
        )

        steps_per_epoch = max(
            1, math.ceil(len(train_loader) / float(max(1, grad_accum)))
        )
        total_steps = max(1, epochs * steps_per_epoch)
        warmup_steps = min(250, max(20, steps_per_epoch // 2))

        def _lr_lambda(step: int) -> float:
            if step < warmup_steps:
                return float(step + 1) / float(warmup_steps)
            prog = float(step - warmup_steps) / float(
                max(1, total_steps - warmup_steps)
            )
            return 0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * prog))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)

        start_epoch = 1
        global_step = 0
        best_score = -1.0
        best_val_loss = 999.0
        best_epoch = 0
        no_improve = 0
        history: list[dict[str, Any]] = []
        train_finished = False

        if resume_state is not None:
            st = resume_state
            _load_lora_state_dict(lm, st["lora_state"])
            optimizer.load_state_dict(st["optimizer"])
            scheduler.load_state_dict(st["scheduler"])
            start_epoch = int(st["epoch"]) + 1
            global_step = int(st["global_step"])
            best_score = float(st["best_score"])
            best_val_loss = float(st["best_val_loss"])
            best_epoch = int(st["best_epoch"])
            no_improve = int(st["no_improve"])
            history = list(st["history"])
            best_file = BestCheckpoint(best_adapter_path, st["best_checkpoint_sha256"])
            restore_training_rng(st["rng_state"], train_ds.rng)
            train_finished = bool(st.get("train_finished", False))
            print(
                f"[Resume] Restored MuScriptor LoRA epoch {st['epoch']}/{epochs} "
                f"(best ValF1={best_score:.4f}, val_loss={best_val_loss:.4f})",
                flush=True,
            )
        else:
            base_loss = evaluate_val_ce_loss(lm, val_loader, device)
            base_f1 = evaluate_val_decode_f1(
                tm, val_ds.songs, max_songs=val_decode_songs, instruments=eval_insts
            )
            print(
                f"[Epoch 00 Zero-Shot] val_loss={base_loss:.4f} | ValDecode@50ms={base_f1}",
                flush=True,
            )
            best_score = float(base_f1["mean_f1"])
            best_val_loss = float(base_loss)
            history.append(
                {
                    "epoch": 0,
                    "train_loss": None,
                    "val_loss": base_loss,
                    "val_f1": base_f1,
                }
            )
            _torch_save_atomic(
                {
                    "epoch": 0,
                    "lora_state": _extract_lora_state_dict(lm),
                    "val_loss": base_loss,
                    "val_f1": base_f1,
                },
                best_adapter_path,
            )
            best_file = BestCheckpoint(best_adapter_path, sha256(best_adapter_path))

        if not train_finished:
            for epoch in range(start_epoch, epochs + 1):
                if pause_file is not None and pause_file.exists():
                    print(
                        f"Pause sentinel detected ({pause_file}); pausing before epoch {epoch}.",
                        flush=True,
                    )
                    return {
                        "paused": True,
                        "last_epoch": epoch - 1,
                        "best_score": best_score,
                        "best_val_loss": best_val_loss,
                    }

                t0 = time.perf_counter()
                lm.train()
                lm.condition_provider.float()
                optimizer.zero_grad(set_to_none=True)
                loss_sum = 0.0
                n_batches = 0

                for b_idx, batch in enumerate(train_loader, start=1):
                    loss = _forward_ce_loss(lm, batch, device)
                    (loss / float(grad_accum)).backward()
                    loss_sum += float(loss.item())
                    n_batches += 1

                    if b_idx % grad_accum == 0 or b_idx == len(train_loader):
                        torch.nn.utils.clip_grad_norm_(lora_params + mel_params, 1.0)
                        optimizer.step()
                        scheduler.step()
                        optimizer.zero_grad(set_to_none=True)
                        global_step += 1

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

                avg_train_loss = round(loss_sum / max(1, n_batches), 5)
                val_loss = evaluate_val_ce_loss(lm, val_loader, device)
                val_f1 = evaluate_val_decode_f1(
                    tm, val_ds.songs, max_songs=val_decode_songs, instruments=eval_insts
                )
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                dt = time.perf_counter() - t0
                cur_lr = optimizer.param_groups[0]["lr"]

                print(
                    f"[Epoch {epoch:02d}/{epochs}] train_loss={avg_train_loss:.4f} "
                    f"val_loss={val_loss:.4f} lr={cur_lr:.2e} ({dt:.1f}s) | "
                    f"ValDecode@50ms F1={val_f1['mean_f1']:.4f} "
                    f"(P={val_f1['mean_p']:.3f} R={val_f1['mean_r']:.3f})",
                    flush=True,
                )
                history.append(
                    {
                        "epoch": epoch,
                        "train_loss": avg_train_loss,
                        "val_loss": val_loss,
                        "lr": cur_lr,
                        "val_f1": val_f1,
                    }
                )

                cur_f1 = float(val_f1["mean_f1"])
                improved = (cur_f1 > best_score + 0.002) or (
                    abs(cur_f1 - best_score) <= 0.002
                    and val_loss < best_val_loss - 1e-3
                )
                if improved:
                    best_score = max(best_score, cur_f1)
                    best_val_loss = min(best_val_loss, val_loss)
                    best_epoch = epoch
                    no_improve = 0
                    best_file.stage(
                        {
                            "epoch": epoch,
                            "lora_state": _extract_lora_state_dict(lm),
                            "val_loss": val_loss,
                            "val_f1": val_f1,
                        },
                    )
                    print(
                        f"  -> Saved new best MuScriptor LoRA (epoch {epoch}, F1={cur_f1:.4f}, val_loss={val_loss:.4f})",
                        flush=True,
                    )
                else:
                    no_improve += 1

                stop_early = no_improve >= patience
                train_finished = stop_early or (epoch >= epochs)
                _torch_save_atomic(
                    {
                        "epoch": epoch,
                        "global_step": global_step,
                        "lora_state": _extract_lora_state_dict(lm),
                        "optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict(),
                        "best_score": best_score,
                        "best_val_loss": best_val_loss,
                        "best_epoch": best_epoch,
                        "no_improve": no_improve,
                        "history": history,
                        "train_finished": train_finished,
                        "best_checkpoint_sha256": best_file.digest,
                        "previous_best_sha256": best_file.previous,
                        "rng_state": capture_training_rng(train_ds.rng),
                        "training_config": training_config,
                    },
                    state_path,
                )
                best_file.publish()

                if stop_early:
                    print(
                        f"  Early stopping at epoch {epoch} (patience={patience})",
                        flush=True,
                    )
                    break
                if (
                    not train_finished
                    and pause_file is not None
                    and pause_file.exists()
                ):
                    print(
                        f"Pause sentinel detected ({pause_file}); saved resumable state after epoch {epoch}.",
                        flush=True,
                    )
                    return {
                        "paused": True,
                        "last_epoch": epoch,
                        "best_score": best_score,
                        "best_val_loss": best_val_loss,
                    }

        best_file.verify()
        best_ck = torch.load(
            str(best_adapter_path), map_location="cpu", weights_only=True
        )
        _load_lora_state_dict(lm, best_ck["lora_state"])
        del optimizer, scheduler
        optimizer = None
        scheduler = None
        lm.cpu()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        print(
            "\nSweeping WiSE-FT LoRA merge scale (0.50, 0.75, 1.00) on full Val split...",
            flush=True,
        )
        wise_sweep: list[dict[str, Any]] = []
        best_merge_scale = 1.0
        best_merge_f1 = -1.0
        best_merge_metrics: dict[str, Any] = {}
        full_val_cap = min(len(val_ds.songs), max(1, int(wise_val_songs)))

        for scale in (0.50, 0.75, 1.00):
            cand_dir = out_dir / f"merged_alpha_{int(round(scale * 100))}"
            cand_path = export_merged_safetensors(
                lm,
                model_size,
                cand_dir,
                merge_scale=scale,
                orig_extra_state=orig_mel_proj_state,
            )
            eval_tm = TranscriptionModel.load_model(
                weights_path=cand_path,
                device=device,
                dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
            )
            if device.type == "cuda":
                eval_tm._model.autocast = TorchAutocast(
                    enabled=True, device_type="cuda", dtype=torch.bfloat16
                )
            disable_mel_conditioner_sync_logging(eval_tm._model)
            m = evaluate_val_decode_f1(
                eval_tm,
                val_ds.songs,
                max_songs=full_val_cap,
                decode_batch_size=16,
                instruments=eval_insts,
            )
            del eval_tm
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            wise_sweep.append({"merge_scale": scale, "val_f1": m})
            print(f"  [LoRA WiSE scale={scale:.2f}] Full Val@50ms: {m}", flush=True)
            if float(m["mean_f1"]) > best_merge_f1:
                best_merge_f1 = float(m["mean_f1"])
                best_merge_scale = scale
                best_merge_metrics = m

        win_dir = out_dir / f"merged_alpha_{int(round(best_merge_scale * 100))}"
        final_weights = out_dir / "model.safetensors"
        final_cfg = out_dir / "config.json"
        shutil.copy2(win_dir / "model.safetensors", final_weights)
        shutil.copy2(win_dir / "config.json", final_cfg)
        for scale in (0.50, 0.75, 1.00):
            shutil.rmtree(
                out_dir / f"merged_alpha_{int(round(scale * 100))}", ignore_errors=True
            )
        print(
            f"Exported best merged MuScriptor-LoRA (scale={best_merge_scale:.2f}, "
            f"Val@50ms={best_merge_f1:.4f}) -> {final_weights}",
            flush=True,
        )

        summary = {
            "paused": False,
            "model_size": model_size,
            "role_mode": role_mode,
            "train_songs": len(train_recs),
            "val_songs": len(val_recs),
            "lora_stats": lora_stats,
            "lora_r": lora_r,
            "lora_alpha": lora_alpha,
            "lr": lr,
            "best_epoch": best_epoch,
            "best_val_loss": best_val_loss,
            "best_merge_scale": best_merge_scale,
            "best_full_val_metrics": best_merge_metrics,
            "merged_weights": str(final_weights),
            "wise_sweep": wise_sweep,
            "history": history,
        }
        _write_json_atomic(summary_path, summary)
        return summary
    finally:
        del tm, optimizer, scheduler
        gc.collect()
        if torch.cuda.is_available():
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
        if gpu_lock is not None:
            gpu_lock.release()


def main() -> None:
    """CLI entry point for MuScriptor guitar corpus LoRA fine-tuning and MIDI export."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus-dir", type=Path, default=DEFAULT_CORPUS_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument(
        "--model-size", choices=("large", "medium", "small"), default="large"
    )
    parser.add_argument("--role-mode", choices=("dual", "lead_only"), default="dual")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--samples-per-epoch", type=int, default=8000)
    parser.add_argument("--val-loss-chunks", type=int, default=360)
    parser.add_argument("--val-decode-songs", type=int, default=16)
    parser.add_argument("--wise-val-songs", type=int, default=72)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=float, default=32.0)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument(
        "--no-train-mel-proj", dest="train_mel_proj", action="store_false", default=True
    )
    parser.add_argument("--pitch-shift-semitones", type=int, default=2)
    parser.add_argument("--max-note-tokens", type=int, default=512)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--pause-file", type=Path, default=None)
    parser.add_argument("--force-gpu-lock", action="store_true")
    parser.add_argument("--export-midis-from", type=Path, default=None)
    parser.add_argument("--export-midis-dir", type=Path, default=None)
    parser.add_argument("--export-split", type=str, default="train")
    parser.add_argument("--export-max-songs", type=int, default=0)
    args = parser.parse_args()

    if args.export_midis_from is not None:
        if args.export_midis_dir is None:
            raise ValueError("--export-midis-dir is required with --export-midis-from")
        res = export_corpus_lead_midis(
            args.export_midis_from,
            args.corpus_dir,
            args.export_midis_dir,
            split=args.export_split,
            max_songs=args.export_max_songs,
            pause_file=args.pause_file,
            force_gpu_lock=args.force_gpu_lock,
        )
        print(json.dumps(res, indent=2), flush=True)
        if res.get("paused"):
            sys.exit(2)
        return

    summary = train_muscriptor_lora(
        args.corpus_dir,
        args.out_dir,
        model_size=args.model_size,
        role_mode=args.role_mode,
        epochs=args.epochs,
        samples_per_epoch=args.samples_per_epoch,
        val_loss_chunks=args.val_loss_chunks,
        val_decode_songs=args.val_decode_songs,
        wise_val_songs=args.wise_val_songs,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        lr=args.lr,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        train_mel_proj=args.train_mel_proj,
        pitch_shift_semitones=args.pitch_shift_semitones,
        max_note_tokens=args.max_note_tokens,
        patience=args.patience,
        seed=args.seed,
        resume=args.resume,
        pause_file=args.pause_file,
        force_gpu_lock=args.force_gpu_lock,
    )
    if summary.get("paused"):
        sys.exit(2)


if __name__ == "__main__":
    main()
