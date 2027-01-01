"""YourMT3+ (YPTF.MoE+Multi) neural polyphonic transcriber wrapper for guitar consensus."""

from __future__ import annotations

import hashlib
from importlib import metadata
from pathlib import Path
import sys
import tempfile
import threading
import time
import types
from typing import Any

import numpy as np
import soundfile as sf
import torch

from src.audio.multimodal_stem_fusion import phase_safe_stereo_to_mono
from src.config import resolve_model_search_dirs
from src.utils.hashing import file_sha256

DEFAULT_YOURMT3_SEARCH_DIRS: tuple[Path, ...] = resolve_model_search_dirs("yourmt3")
GUITAR_GM_PROGRAMS: frozenset[int] = frozenset(range(24, 32))

_ADAPTER_CACHE: dict[tuple[str, str], tuple[str, Any]] = {}
_ADAPTER_LOCK = threading.RLock()


def yourmt3_runtime() -> dict[str, Any] | None:
    """Identify the installed adapter, decoder and phase-safe preprocessing."""
    try:
        import mt3_infer

        root = Path(mt3_infer.__file__).resolve().parent
        digest = hashlib.sha256()
        if not (root / "adapters" / "yourmt3.py").is_file():
            return None
        for path in sorted(root.rglob("*")):
            if path.suffix in {".py", ".json", ".yaml", ".yml"}:
                digest.update(path.relative_to(root).as_posix().encode() + b"\0")
                digest.update(bytes.fromhex(file_sha256(path)))
        return {
            "adapter_sha256": digest.hexdigest(),
            "wrapper_sha256": file_sha256(__file__),
            "downmix_sha256": file_sha256(
                Path(__file__).parents[1] / "audio" / "multimodal_stem_fusion.py"
            ),
            "device": "cuda" if torch.cuda.is_available() else "cpu",
            "libsndfile": sf.__libsndfile_version__,
            "packages": {
                name: metadata.version(name)
                for name in (
                    "mt3-infer",
                    "torch",
                    "transformers",
                    "numpy",
                    "soundfile",
                    "pretty-midi",
                    "mido",
                    "scipy",
                    "librosa",
                )
            },
        }
    except (ImportError, OSError, TypeError):
        return None


def discover_yourmt3_checkpoint(
    search_dirs: list[Path] | tuple[Path, ...] = DEFAULT_YOURMT3_SEARCH_DIRS,
) -> Path | None:
    """Return the preferred local YourMT3+ checkpoint if installed on disk."""
    candidates: list[tuple[int, Path]] = []
    for root in search_dirs:
        if not root.is_dir():
            continue
        for ckpt in sorted(root.rglob("*.ckpt")):
            if not ckpt.is_file():
                continue
            low = str(ckpt).lower()
            if "moe" in low and "ps2" in low:
                priority = 0
            elif "moe" in low:
                priority = 1
            elif "mc13" in low:
                priority = 2
            else:
                priority = 3
            candidates.append((priority, ckpt))
    if not candidates:
        return None
    candidates.sort(key=lambda item: (item[0], str(item[1])))
    return candidates[0][1]


def is_yourmt3_available(checkpoint_path: Path | None = None) -> bool:
    """Return True if mt3-infer and a local YourMT3+ checkpoint are both available."""
    ckpt = checkpoint_path or discover_yourmt3_checkpoint()
    if ckpt is None or not Path(ckpt).is_file():
        return False
    try:
        import mt3_infer  # noqa: F401
    except ImportError:
        return False
    return True


def _install_yourmt3_transformers_compat() -> None:
    """Provide lightweight compatibility shims for YourMT3 under transformers 5.x."""
    if "transformers.utils.model_parallel_utils" not in sys.modules:
        mp_mod = types.ModuleType("transformers.utils.model_parallel_utils")

        def _assert_device_map(*_args: Any, **_kwargs: Any) -> None:
            return None

        def _get_device_map(
            n_layers: int, devices: list[int] | tuple[int, ...]
        ) -> dict[int, list[int]]:
            return {d: list(range(n_layers)) for d in devices}

        mp_mod.assert_device_map = _assert_device_map  # type: ignore[attr-defined]
        mp_mod.get_device_map = _get_device_map  # type: ignore[attr-defined]
        sys.modules["transformers.utils.model_parallel_utils"] = mp_mod

    import transformers.pytorch_utils as pytorch_utils
    from transformers.modeling_utils import PreTrainedModel

    if not hasattr(pytorch_utils, "find_pruneable_heads_and_indices"):

        def _find_pruneable_heads_and_indices(
            heads: Any,
            n_heads: int,
            head_size: int,
            already_pruned_heads: set[int],
        ) -> tuple[set[int], None]:
            del n_heads, head_size
            return set(heads) - set(already_pruned_heads), None

        pytorch_utils.find_pruneable_heads_and_indices = (  # type: ignore[attr-defined]
            _find_pruneable_heads_and_indices
        )

    if not hasattr(pytorch_utils, "prune_linear_layer"):

        def _prune_linear_layer(layer: Any, index: Any, dim: int = 0) -> Any:
            del index, dim
            return layer

        any_pytorch_utils: Any = pytorch_utils
        any_pytorch_utils.prune_linear_layer = _prune_linear_layer

    if not hasattr(PreTrainedModel, "get_head_mask"):

        def _get_head_mask(
            self: Any,
            head_mask: Any,
            num_hidden_layers: int,
            is_attention_chunked: bool = False,
        ) -> Any:
            del self, is_attention_chunked
            if head_mask is None:
                return [None] * num_hidden_layers
            return head_mask

        PreTrainedModel.get_head_mask = _get_head_mask  # type: ignore[attr-defined]


def _patch_yourmt3_t5_attention_blocks(model: Any) -> None:
    """Bridge YourMT3's tuple KV-cache contract onto transformers 5.x T5 blocks."""
    from transformers.cache_utils import DynamicCache, EncoderDecoderCache
    from transformers.models.t5.modeling_t5 import (
        T5LayerCrossAttention,
        T5LayerSelfAttention,
    )

    for module in model.modules():
        if isinstance(module, T5LayerSelfAttention):
            module.SelfAttention.layer_idx = 0

            def _self_attn_forward(
                self_mod: Any,
                hidden_states: torch.Tensor,
                attention_mask: torch.Tensor | None = None,
                position_bias: torch.Tensor | None = None,
                layer_head_mask: torch.Tensor | None = None,
                past_key_value: tuple[torch.Tensor, torch.Tensor] | None = None,
                use_cache: bool = False,
                output_attentions: bool = False,
            ) -> tuple[Any, ...]:
                del layer_head_mask
                normed = self_mod.layer_norm(hidden_states)
                cache = DynamicCache()
                if past_key_value is not None:
                    cache.update(past_key_value[0], past_key_value[1], 0)
                attn_out, pos_bias, attn_weights = self_mod.SelfAttention(
                    normed,
                    mask=attention_mask,
                    position_bias=position_bias,
                    past_key_values=cache,
                )
                out = hidden_states + self_mod.dropout(attn_out)
                layer0: Any = cache.layers[0]
                present = (layer0.keys, layer0.values) if use_cache else None
                result: tuple[Any, ...] = (out, present, pos_bias)
                if output_attentions:
                    result = result + (attn_weights,)
                return result

            any_self_mod: Any = module
            any_self_mod.forward = types.MethodType(_self_attn_forward, module)

        elif isinstance(module, T5LayerCrossAttention):
            module.EncDecAttention.layer_idx = 0

            def _cross_attn_forward(
                self_mod: Any,
                hidden_states: torch.Tensor,
                key_value_states: torch.Tensor | None = None,
                attention_mask: torch.Tensor | None = None,
                position_bias: torch.Tensor | None = None,
                layer_head_mask: torch.Tensor | None = None,
                past_key_value: tuple[torch.Tensor, torch.Tensor] | None = None,
                use_cache: bool = False,
                query_length: int | None = None,
                output_attentions: bool = False,
            ) -> tuple[Any, ...]:
                del layer_head_mask, query_length
                normed = self_mod.layer_norm(hidden_states)
                cache = EncoderDecoderCache(DynamicCache(), DynamicCache())
                if past_key_value is not None:
                    cache.cross_attention_cache.update(
                        past_key_value[0], past_key_value[1], 0
                    )
                    cache.is_updated[0] = True
                attn_out, pos_bias, attn_weights = self_mod.EncDecAttention(
                    normed,
                    mask=attention_mask,
                    key_value_states=key_value_states,
                    position_bias=position_bias,
                    past_key_values=cache,
                )
                out = hidden_states + self_mod.dropout(attn_out)
                cross_layer0: Any = cache.cross_attention_cache.layers[0]
                present = (
                    (cross_layer0.keys, cross_layer0.values) if use_cache else None
                )
                result: tuple[Any, ...] = (out, present, pos_bias)
                if output_attentions:
                    result = result + (attn_weights,)
                return result

            any_cross_mod: Any = module
            any_cross_mod.forward = types.MethodType(_cross_attn_forward, module)


def load_yourmt3_adapter(
    checkpoint_path: Path | None = None,
    *,
    device: str = "auto",
) -> Any:
    """Load and cache the YourMT3Adapter with transformers 5.x compatibility."""
    ckpt = Path(checkpoint_path) if checkpoint_path else discover_yourmt3_checkpoint()
    if ckpt is None or not ckpt.is_file():
        raise FileNotFoundError("No local YourMT3+ checkpoint found")

    resolved_device = (
        ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    )
    with _ADAPTER_LOCK:
        cache_key = (str(ckpt.absolute()), resolved_device)
        digest = file_sha256(ckpt)
        if cache_key in _ADAPTER_CACHE:
            if _ADAPTER_CACHE[cache_key][0] == digest:
                return _ADAPTER_CACHE[cache_key][1]
            del _ADAPTER_CACHE[cache_key]

        _install_yourmt3_transformers_compat()
        from mt3_infer.adapters.yourmt3 import YourMT3Adapter

        adapter = YourMT3Adapter(model_key="yptf_moe_nops")
        adapter.load_model(checkpoint_path=str(ckpt), device=resolved_device)
        _patch_yourmt3_t5_attention_blocks(adapter.model)
        if file_sha256(ckpt) != digest:
            raise ValueError("YourMT3+ checkpoint changed during loading")
        _ADAPTER_CACHE[cache_key] = (digest, adapter)
        return adapter


def unload_yourmt3_model() -> None:
    """Unload any cached YourMT3+ adapter and release GPU VRAM."""
    with _ADAPTER_LOCK:
        _ADAPTER_CACHE.clear()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _deduplicate_yourmt3_notes(
    notes: list[dict[str, Any]],
    *,
    onset_tol_sec: float = 0.030,
) -> list[dict[str, Any]]:
    """Collapse duplicate same-pitch detections across clean/distortion MIDI tracks."""
    if not notes:
        return []
    ordered = sorted(
        notes,
        key=lambda n: (
            float(n["t"]),
            int(n["midi"]),
            -int(n["program"] in GUITAR_GM_PROGRAMS),
            -float(n["d"]),
        ),
    )
    deduped: list[dict[str, Any]] = []
    for note in ordered:
        matched_idx: int | None = None
        for idx in range(len(deduped) - 1, -1, -1):
            prev = deduped[idx]
            if float(note["t"]) - float(prev["t"]) > onset_tol_sec:
                break
            if int(prev["midi"]) == int(note["midi"]):
                matched_idx = idx
                break
        if matched_idx is None:
            deduped.append(dict(note))
        else:
            prev = deduped[matched_idx]
            prev["d"] = round(max(float(prev["d"]), float(note["d"])), 4)
            prev["strength"] = round(
                max(float(prev["strength"]), float(note["strength"])), 3
            )
            if (
                int(note["program"]) in GUITAR_GM_PROGRAMS
                and int(prev["program"]) not in GUITAR_GM_PROGRAMS
            ):
                prev["program"] = int(note["program"])
                prev["instrument_name"] = str(note["instrument_name"])
    return deduped


def transcribe_guitar_with_yourmt3(
    audio_or_path: str | Path | np.ndarray,
    *,
    sample_rate: int | None = None,
    origin_sec: float = 0.0,
    checkpoint_path: Path | None = None,
    device: str = "auto",
    guitar_programs_only: bool = False,
    phase_safe: bool = True,
    min_pitch: int = 36,
    max_pitch: int = 88,
    min_duration_sec: float = 0.03,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Transcribe an isolated guitar stem or mix with YourMT3+ (YPTF.MoE+Multi)."""
    import pretty_midi

    if isinstance(audio_or_path, (str, Path)):
        raw_audio, sr = sf.read(str(audio_or_path), dtype="float32")
        sr = int(sr)
    else:
        if sample_rate is None:
            raise ValueError("sample_rate is required when passing a numpy array")
        raw_audio = np.asarray(audio_or_path, dtype=np.float32)
        sr = int(sample_rate)

    if phase_safe:
        mono, mono_report = phase_safe_stereo_to_mono(raw_audio, sample_rate=sr)
    elif raw_audio.ndim > 1:
        mono = np.mean(raw_audio, axis=-1, dtype=np.float32)
        mono_report = {"mode": "mean_mono"}
    else:
        mono = raw_audio.astype(np.float32, copy=False)
        mono_report = {"mode": "already_mono"}

    adapter = load_yourmt3_adapter(checkpoint_path=checkpoint_path, device=device)
    t0 = time.perf_counter()
    midi_file = adapter.transcribe(mono, sr=sr)
    elapsed = time.perf_counter() - t0

    with tempfile.TemporaryDirectory() as tmpdir:
        midi_path = Path(tmpdir) / "yourmt3.mid"
        midi_file.save(str(midi_path))
        pm = pretty_midi.PrettyMIDI(str(midi_path))

    program_counts: dict[str, int] = {}
    extracted: list[dict[str, Any]] = []
    for inst in pm.instruments:
        label = f"{inst.program}:{inst.name or 'unknown'}"
        program_counts[label] = len(inst.notes)
        if inst.is_drum:
            continue
        if guitar_programs_only and int(inst.program) not in GUITAR_GM_PROGRAMS:
            continue
        for note in inst.notes:
            pitch = int(note.pitch)
            if pitch < min_pitch or pitch > max_pitch:
                continue
            dur = max(min_duration_sec, float(note.end) - float(note.start))
            vel = max(1, min(127, int(note.velocity)))
            base_strength = 0.85 if int(inst.program) in GUITAR_GM_PROGRAMS else 0.72
            extracted.append(
                {
                    "t": round(float(note.start) + float(origin_sec), 4),
                    "d": round(dur, 4),
                    "midi": pitch,
                    "velocity": vel,
                    "strength": round(base_strength * (0.65 + 0.35 * (vel / 127.0)), 3),
                    "program": int(inst.program),
                    "instrument_name": str(inst.name or ""),
                    "source": "yourmt3",
                }
            )

    deduped = _deduplicate_yourmt3_notes(extracted)
    meta: dict[str, Any] = {
        "backend": "yourmt3_yptf_moe_nops",
        "checkpoint": str(checkpoint_path or discover_yourmt3_checkpoint() or ""),
        "elapsed_sec": round(elapsed, 2),
        "mono_report": mono_report,
        "program_counts": program_counts,
        "raw_note_count": len(extracted),
        "note_count": len(deduped),
    }
    return deduped, meta


def yourmt3_notes_to_candidates(
    notes: list[dict[str, Any]],
    *,
    guitar_programs_only: bool = False,
) -> list[tuple[float, float, int, float]]:
    """Convert YourMT3+ note dicts into auxiliary candidate tuples for tab refinement."""
    out: list[tuple[float, float, int, float]] = []
    for note in notes:
        if guitar_programs_only and int(note.get("program", -1)) not in (
            GUITAR_GM_PROGRAMS
        ):
            continue
        t0 = float(note["t"])
        dur = max(0.04, float(note.get("d", 0.1)))
        pitch = int(note["midi"])
        strength = float(note.get("strength", 0.85))
        out.append((round(t0, 4), round(t0 + dur, 4), pitch, round(strength, 3)))
    return out
