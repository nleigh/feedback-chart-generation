"""Fine-tune TART Stage-3 AudioFret (AudioConditionedFretT5) on lag-audited guitar corpus recordings."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import random
import sys
import time
from collections.abc import Mapping
from contextlib import ExitStack
from pathlib import Path
from typing import Any

from src.training.random_state import (
    capture_training_rng as capture_audiofret_rng,
    restore_training_rng as restore_audiofret_rng,
)
from src.training.corpus_schema import sha256
from src.training.epoch_checkpoint import (
    BestCheckpoint,
    load_resume_state,
    fitting_identity,
)
import numpy as np
import soundfile as sf
import torch
from torch.utils.data import DataLoader, Dataset

os.environ.setdefault("USE_TF", "0")

REPO_ROOT = Path(__file__).resolve().parents[3]
TART_UPSTREAM = REPO_ROOT / "scratch" / "tart-trial" / "upstream"
TART_FRET_SRC = TART_UPSTREAM / "t5_fretting_transformer" / "src"
DEFAULT_PRETRAINED_AUDIOFRET = TART_UPSTREAM / "models" / "string-fret" / "audiofret.pt"
DEFAULT_TOKENIZER_DIR = (
    TART_UPSTREAM / "t5_fretting_transformer" / "universal_tokenizer"
)
DEFAULT_CORPUS_DIR = REPO_ROOT / "scratch" / "tart-corpus"
for p in (
    str(TART_UPSTREAM),
    str(TART_FRET_SRC),
    str(TART_UPSTREAM / "pipeline_utils" / "midi_utils"),
    str(REPO_ROOT / "scripts"),
    str(REPO_ROOT),
):
    if p not in sys.path:
        sys.path.insert(0, p)

from src.config import resolve_models_dir  # noqa: E402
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
from src.training.wise_ft import interpolate_wise_ft  # noqa: E402

DEFAULT_OUT_DIR = resolve_models_dir() / "tart-finetuned" / "audiofret"
from src.ml.note_duration_policy import normalize_analysis_durations  # noqa: E402
from src.training.audiofret_exposure import (  # noqa: E402
    DETECTOR_ANALYSIS_MIN_SEC,
    balance_training_chunks,
    chunk_notes,
    exposure_summary,
    fixed_target_window,
    has_fingering,
    require_unmatched_training_windows,
    validate_detector_context_cache,
)
from src.training.playability_losses import (  # noqa: E402
    build_tab_token_table,
    playability_aux_loss,
)


def expand_pretrained_first_conv_to_spectral_cues(
    state_dict: Mapping[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Warm-start a 3-channel spectral-cue CNN from 1-channel AudioFret weights.

    Copies every first-convolution weight tensor ``(*, 1, k, k)`` into the
    ``[:, 0:1, :, :]`` slice of a new ``(*, 3, k, k)`` tensor and
    zero-initializes the two appended spectral-cue input channels, so a
    spectral-cue model reproduces the pretrained mel response exactly at step
    0 (T-R26-2, Noise2Fret arXiv:2608.30854).

    Args:
        state_dict: Pretrained state dict; keys ending in ``cnn.0.weight`` are
            treated as first-convolution weights.

    Returns:
        A new state dict with expanded first-convolution weights. Tensors with
            three input channels pass through unchanged (idempotent).

    Raises:
        ValueError: If no first-convolution tensor is found or a candidate has
            an unexpected channel count.
    """
    expanded: dict[str, torch.Tensor] = dict(state_dict)
    found = 0
    for key, value in state_dict.items():
        if not key.endswith("cnn.0.weight") or value.ndim != 4:
            continue
        if value.shape[1] == 3:
            found += 1
            continue
        if value.shape[1] != 1:
            raise ValueError(
                f"{key}: expected a 1-channel pretrained conv weight, "
                f"got {value.shape[1]} input channels"
            )
        new_weight = torch.zeros(
            (value.shape[0], 3, value.shape[2], value.shape[3]),
            dtype=value.dtype,
            device=value.device,
        )
        new_weight[:, 0:1, :, :] = value
        expanded[key] = new_weight
        found += 1
    if not found:
        raise ValueError("State dict contains no cnn.0.weight first-convolution tensor")
    return expanded


def _audiofret_playability_aux_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    chord_cluster_ids: torch.Tensor | None,
    tab_token_info: Mapping[int, tuple[int, int]],
    weight: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Scale the T-R26-2 playability priors by the configured auxiliary weight.

    Args:
        logits: Decoder logits over the full vocabulary.
        labels: Teacher-forced decoder labels (``-100`` ignores positions).
        chord_cluster_ids: Per-position chord cluster tags (``-1`` = none).
        tab_token_info: Token id to ``(string, fret)`` table for TAB tokens.
        weight: Auxiliary weight applied to the summed prior terms.

    Returns:
        Tuple of the weighted scalar loss and the unweighted component values
        for telemetry.
    """
    _, components = playability_aux_loss(
        logits,
        tab_token_info=tab_token_info,
        labels=labels,
        chord_cluster_ids=chord_cluster_ids,
    )
    total = weight * sum(components.values())
    return total, {name: float(value.item()) for name, value in components.items()}


def map_tuning_to_known_conditioning(
    tuning_high_to_low: list[int] | tuple[int, ...],
) -> tuple[int, ...]:
    """Map any 6-string tuning (high-to-low MIDI) to a trained AudioFret tuning token."""
    known: tuple[tuple[int, ...], ...] = (
        (64, 59, 55, 50, 45, 40),
        (63, 58, 54, 49, 44, 39),
        (62, 57, 53, 48, 43, 38),
        (64, 59, 55, 50, 45, 38),
    )
    tup = tuple(int(x) for x in tuning_high_to_low)
    if tup in known:
        return tup
    if len(tup) == 6 and (tup[4] - tup[5]) >= 7:
        return (64, 59, 55, 50, 45, 38)
    return min(
        known[:3],
        key=lambda cand: sum(abs(a - b) for a, b in zip(cand, tup)),
    )


def build_rest_split_chunks(
    notes: list[dict[str, Any]],
    *,
    max_notes: int = 80,
    stride: int = 45,
    rest_split_sec: float = 2.0,
) -> list[tuple[int, int]]:
    """Split song notes on >=2s rests and 45-note sliding strides aligned to chords."""
    n_total = len(notes)
    if n_total < 4:
        return []
    phrases: list[tuple[int, int]] = []
    p_start = 0
    for idx in range(1, n_total):
        prev_end = float(notes[idx - 1]["start"]) + float(notes[idx - 1]["duration"])
        if (
            float(notes[idx]["start"]) - prev_end >= rest_split_sec
            and (idx - p_start) >= 6
        ):
            phrases.append((p_start, idx))
            p_start = idx
    phrases.append((p_start, n_total))

    ranges: list[tuple[int, int]] = []
    for ph_s, ph_e in phrases:
        if (ph_e - ph_s) <= max_notes:
            if (ph_e - ph_s) >= 4:
                ranges.append((ph_s, ph_e))
            continue
        cur = ph_s
        previous_start = ph_s - 1
        previous_end = ph_s
        while cur < ph_e:
            while (
                cur > ph_s
                and abs(float(notes[cur]["start"]) - float(notes[cur - 1]["start"]))
                < 0.02
            ):
                cur -= 1
            if cur <= previous_start:
                cur = previous_end
            end = min(ph_e, cur + max_notes)
            while (
                end < ph_e
                and abs(float(notes[end]["start"]) - float(notes[end - 1]["start"]))
                < 0.02
            ):
                end += 1
            if (end - cur) >= 4 and (not ranges or ranges[-1] != (cur, end)):
                ranges.append((cur, end))
            if end >= ph_e:
                break
            previous_start, previous_end = cur, end
            cur += stride
    return ranges


def _align_stage1_to_gt_notes(
    stage1_events: list[dict[str, Any]],
    gt_notes: list[dict[str, Any]],
    *,
    onset_tol: float = 0.050,
    preserve_context: bool = False,
) -> list[dict[str, Any]]:
    """Attach known fingering targets, optionally retaining unlabeled detections."""
    used_s1: set[int] = set()
    aligned: list[dict[str, Any]] = []
    for gt in gt_notes:
        gt_t = float(gt["start"])
        gt_p = int(gt["pitch"])
        best_i = None
        best_dt = onset_tol + 1.0
        for i, s1 in enumerate(stage1_events):
            if i in used_s1:
                continue
            if int(s1["midi_note"]) != gt_p:
                continue
            dt = abs(float(s1["onset_time"]) - gt_t)
            if dt <= onset_tol and dt < best_dt:
                best_dt = dt
                best_i = i
        if best_i is not None:
            used_s1.add(best_i)
            s1 = stage1_events[best_i]
            dur = max(0.04, float(s1["offset_time"]) - float(s1["onset_time"]))
            aligned.append(
                {
                    "start": round(float(s1["onset_time"]), 4),
                    "duration": round(dur, 4),
                    "pitch": gt_p,
                    "string": int(gt["string"]),
                    "fret": int(gt["fret"]),
                }
            )
    aligned.sort(key=lambda x: (x["start"], x["pitch"]))
    if preserve_context:
        for i, event in enumerate(stage1_events):
            if i not in used_s1:
                aligned.append(
                    {
                        "start": round(float(event["onset_time"]), 4),
                        "duration": round(
                            max(
                                0.04,
                                float(event["offset_time"])
                                - float(event["onset_time"]),
                            ),
                            4,
                        ),
                        "pitch": int(event["midi_note"]),
                        "string": None,
                        "fret": None,
                    }
                )
        aligned.sort(key=lambda x: (x["start"], x["pitch"]))
    return aligned


def _duration_token(notes: list[dict[str, Any]], index: int) -> int:
    note = notes[index]
    if "context_duration_token" in note:
        return int(note["context_duration_token"])
    chord = (
        index + 1 < len(notes)
        and abs(float(notes[index + 1]["start"]) - float(note["start"])) < 0.02
    )
    duration = int(round(float(note["duration"]) * 1000.0 / 100.0)) * 100
    return 0 if chord else max(100, min(duration, 5000))


def apply_synthetic_capo_augmentation(
    notes: list[dict[str, Any]],
    cond_capo: int,
    rng: random.Random,
    *,
    prob: float = 0.25,
    max_capo: int = 7,
) -> tuple[list[dict[str, Any]], int]:
    """Synthetically shift CAPO<0> fretted chunks to CAPO<1..7> while preserving pitch."""
    if cond_capo != 0 or prob <= 0.0 or not notes or rng.random() >= prob:
        return notes, cond_capo
    frets = [
        int(n["fret"])
        for n in notes
        if n.get("string") is not None and n.get("fret") is not None
    ]
    if not frets:
        return notes, cond_capo
    min_fret = min(frets)
    if min_fret < 1:
        return notes, cond_capo
    upper = min(max(1, int(max_capo)), min_fret)
    syn_capo = rng.randint(1, upper)
    shifted: list[dict[str, Any]] = []
    for n in notes:
        if n.get("string") is not None and n.get("fret") is not None:
            shifted.append({**n, "fret": int(n["fret"]) - syn_capo})
        else:
            shifted.append(n)
    return shifted, syn_capo


def _integer(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _tab_position(note: dict[str, Any]) -> tuple[int, int]:
    string, fret = note["string"], note["fret"]
    if (
        not _integer(string)
        or not 1 <= string <= 6
        or not _integer(fret)
        or not 0 <= fret <= 24
    ):
        raise ValueError("Invalid AudioFret string or fret")
    return string, fret


def audiofret_labels(
    ann: dict[str, Any],
) -> tuple[list[dict[str, Any]], tuple[int, ...], tuple[int, ...]]:
    """Validate the source convention and return one-based high-to-low targets."""
    version = ann.get("version")
    if version is not None and (not _integer(version) or version != 1):
        raise ValueError("Unsupported AudioFret annotation version")
    capo = ann.get("capo", 0)
    if not _integer(capo) or not 0 <= capo <= 24:
        raise ValueError("Invalid AudioFret capo")
    effective = tuple(reversed(ann.get("effective_open_midi", [])))
    tuning = tuple(ann.get("tuning_high_to_low") or (p - capo for p in effective))
    opens = tuple(p + capo for p in tuning)
    if len(opens) != 6 or (effective and opens != effective):
        raise ValueError("Inconsistent AudioFret tuning and capo")
    targets = []
    for note in ann["lead_notes"]:
        if version == 1:
            if not _integer(note["string"]):
                raise ValueError("Invalid AudioFret string index")
            note = {**note, "string": 6 - note["string"]}
        string, fret = _tab_position(note)
        if opens[string - 1] + fret != note["pitch"]:
            raise ValueError("AudioFret pitch disagrees with string and fret")
        targets.append(note)
    return targets, tuning, opens


def _build_note_tokens(
    notes: list[dict[str, Any]], pitch_shift: int = 0
) -> tuple[list[str], list[str]]:
    enc_tokens: list[str] = []
    dec_tokens: list[str] = []
    for i, note in enumerate(notes):
        token_dur = _duration_token(notes, i)
        pitch = max(0, min(127, int(note["pitch"]) + int(pitch_shift)))
        enc_tokens.extend(
            [
                f"NOTE_ON<{pitch}>",
                f"TIME_SHIFT<{token_dur}>",
                f"NOTE_OFF<{pitch}>",
            ]
        )
        if note.get("string") is None or note.get("fret") is None:
            dec_tokens.extend(["<pad>", "<pad>"])
            continue
        s, f = _tab_position(note)
        dec_tokens.extend([f"TAB<{s},{f}>", f"TIME_SHIFT<{token_dur}>"])
    return enc_tokens, dec_tokens


def _load_midi_events_for_alignment(midi_path: Path) -> list[dict[str, Any]]:
    import pretty_midi

    pm = pretty_midi.PrettyMIDI(str(midi_path))
    events: list[dict[str, Any]] = []
    for inst in pm.instruments:
        if inst.is_drum:
            continue
        for note in inst.notes:
            events.append(
                {
                    "onset_time": float(note.start),
                    "offset_time": float(note.end),
                    "midi_note": int(note.pitch),
                }
            )
    events.sort(key=lambda e: (e["onset_time"], e["midi_note"]))
    return events


def _feature_digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _save_features(payload: dict[str, Any], path: Path, identity: str) -> None:
    _torch_save_atomic(payload, path)
    _write_json_atomic(
        path.with_suffix(path.suffix + ".receipt"),
        {"key": identity, "sha256": _feature_digest(path)},
    )


def _load_features(path: Path, identity: str) -> dict[str, Any]:
    receipt = json.loads(path.with_suffix(path.suffix + ".receipt").read_bytes())
    with path.open("rb") as stream:
        if receipt != {
            "key": identity,
            "sha256": hashlib.file_digest(stream, "sha256").hexdigest(),
        }:
            raise ValueError("Feature artifact changed")
        stream.seek(0)
        return torch.load(stream, map_location="cpu", weights_only=False)


def song_input_digests(
    row: dict[str, Any], external_midi_dir: Path | None, validate_detector_inputs: bool
) -> dict[str, str | None]:
    """Bind both stems, labels and only the MIDI view used by this split."""
    inputs: dict[str, str | None] = {
        key: sha256(Path(row[key]))
        for key in ("annotations", "guitar_16k", "guitar_22k")
    }
    inputs["midi"] = None
    if external_midi_dir is not None and (
        row["split"] == "train" or validate_detector_inputs
    ):
        midi = external_midi_dir / f"{row['song_id']}.mid"
        if midi.is_file():
            if not midi.stat().st_size:
                raise ValueError(f"Empty external MIDI for {row['song_id']}")
            inputs["midi"] = sha256(midi)
    return inputs


def _extract_song_mel_cache(
    records: list[dict[str, Any]],
    audio_config: Any,
    *,
    stage1_ckpt: Path | None = None,
    stage1_thresholds: dict[str, float] | None = None,
    external_midi_dir: Path | None = None,
    validate_detector_inputs: bool = False,
    preserve_detector_context: bool = False,
    analysis_min_duration: float = 0.0,
    song_cache_dir: Path | None = None,
    expected_sources: dict[str, dict[str, str | None]] | None = None,
    expected_stage1_sha256: str | None = None,
    device: str = "cuda",
) -> list[dict[str, Any]]:
    """Pre-extract float16 mel patches for GT, Stage-1 (Kong/hFT), and external MIDI views."""
    from fret_t5.audio_features import AudioFeatureExtractor

    extractor = AudioFeatureExtractor(audio_config)

    s1_model = None
    s1_arch = "kong_crnn"
    pp = None
    if stage1_ckpt is not None and stage1_ckpt.is_file():
        from finetune_tart_stage1 import (
            CLASSES_NUM,
            FRAMES_PER_SECOND,
            _predict_song_probs,
            build_stage1_model,
        )
        from utilities import RegressionPostProcessor

        from src.ml.stage1_hft import detect_stage1_arch

        ck = torch.load(str(stage1_ckpt), map_location="cpu", weights_only=False)
        s1_arch = detect_stage1_arch(ck)
        s1_model, _ = build_stage1_model(s1_arch, stage1_ckpt)
        if expected_stage1_sha256 and sha256(stage1_ckpt) != expected_stage1_sha256:
            raise ValueError("Stage-1 weights changed while loading")
        s1_model.to(device).eval()
        th = stage1_thresholds or {}
        pp = RegressionPostProcessor(
            FRAMES_PER_SECOND,
            classes_num=CLASSES_NUM,
            onset_threshold=float(th.get("onset_threshold", 0.17)),
            offset_threshold=float(th.get("offset_threshold", 0.30)),
            frame_threshold=float(th.get("frame_threshold", 0.29)),
            pedal_offset_threshold=0.2,
        )
        print(
            f"Generating Stage-1 [{s1_arch}] aligned noisy-MIDI views using {stage1_ckpt.name}...",
            flush=True,
        )
    if external_midi_dir is not None and external_midi_dir.is_dir():
        print(
            f"Loading external aligned MIDI views from {external_midi_dir}...",
            flush=True,
        )

    t0 = time.perf_counter()
    song_caches: list[dict[str, Any]] = []
    infer_bs = 2 if s1_arch == "hft_transformer" else 8
    use_bf16 = bool(s1_arch == "hft_transformer" and str(device).startswith("cuda"))

    def verify_song(row: dict[str, Any]) -> None:
        if (
            expected_sources is not None
            and song_input_digests(row, external_midi_dir, validate_detector_inputs)
            != expected_sources[row["song_id"]]
        ):
            raise ValueError(f"AudioFret inputs changed for {row['song_id']}")

    for idx, rec in enumerate(records):
        verify_song(rec)

        song_cache_path = (
            song_cache_dir / f"{rec['song_id']}.pt" if song_cache_dir else None
        )
        if (
            song_cache_path is not None
            and song_cache_path.is_file()
            and song_cache_path.with_suffix(".pt.receipt").is_file()
        ):
            cached_song = _load_features(song_cache_path, song_cache_path.parent.name)
            if (
                cached_song["song_id"] != rec["song_id"]
                or cached_song["split"] != rec["split"]
            ):
                raise ValueError("Per-song cache identity mismatch")
            song_caches.append(cached_song)
            continue
        ann = json.loads(Path(rec["annotations"]).read_text(encoding="utf-8"))
        wav22, sr22 = sf.read(str(rec["guitar_22k"]), dtype="float32")
        if wav22.ndim > 1:
            wav22 = np.mean(wav22, axis=-1, dtype=np.float32)

        lead_notes, tuning_hl, eff_open_hl = audiofret_labels(ann)
        gt_notes = normalize_analysis_durations(
            lead_notes,
            analysis_min_duration,
            time_key="start",
            duration_key="duration",
            pitch_key="pitch",
        )
        mels_gt = np.stack(
            [
                extractor.extract_mel_segment(
                    wav22, int(sr22), float(n["start"]), float(n["duration"])
                )
                for n in gt_notes
            ],
            axis=0,
        ).astype(np.float16)

        noisy_notes: list[dict[str, Any]] = []
        mels_noisy: np.ndarray | None = None
        kong_event_count = 0
        if (
            s1_model is not None
            and pp is not None
            and (rec.get("split") == "train" or validate_detector_inputs)
        ):
            wav16, _ = sf.read(str(rec["guitar_16k"]), dtype="float32")
            if wav16.ndim > 1:
                wav16 = np.mean(wav16, axis=-1, dtype=np.float32)
            probs = _predict_song_probs(
                s1_model, wav16, device, batch_size=infer_bs, use_bf16=use_bf16
            )
            est_events, _ = pp.output_dict_to_midi_events(probs)
            kong_event_count = len(est_events)
            noisy_notes = _align_stage1_to_gt_notes(
                est_events, gt_notes, preserve_context=preserve_detector_context
            )
            noisy_notes = normalize_analysis_durations(
                noisy_notes,
                analysis_min_duration,
                time_key="start",
                duration_key="duration",
                pitch_key="pitch",
            )
            if len(noisy_notes) >= 6:
                mels_noisy = np.stack(
                    [
                        extractor.extract_mel_segment(
                            wav22, int(sr22), float(n["start"]), float(n["duration"])
                        )
                        for n in noisy_notes
                    ],
                    axis=0,
                ).astype(np.float16)

        ext_notes: list[dict[str, Any]] = []
        mels_ext: np.ndarray | None = None
        external_event_count = 0
        if external_midi_dir is not None and (
            rec.get("split") == "train" or validate_detector_inputs
        ):
            ext_mid = external_midi_dir / f"{rec['song_id']}.mid"
            if ext_mid.is_file() and ext_mid.stat().st_size > 0:
                try:
                    ext_events = _load_midi_events_for_alignment(ext_mid)
                    external_event_count = len(ext_events)
                    ext_notes = _align_stage1_to_gt_notes(
                        ext_events, gt_notes, preserve_context=preserve_detector_context
                    )
                    ext_notes = normalize_analysis_durations(
                        ext_notes,
                        analysis_min_duration,
                        time_key="start",
                        duration_key="duration",
                        pitch_key="pitch",
                    )
                    if len(ext_notes) >= 6:
                        mels_ext = np.stack(
                            [
                                extractor.extract_mel_segment(
                                    wav22,
                                    int(sr22),
                                    float(n["start"]),
                                    float(n["duration"]),
                                )
                                for n in ext_notes
                            ],
                            axis=0,
                        ).astype(np.float16)
                except Exception:
                    if validate_detector_inputs:
                        raise
                    ext_notes = []
                    mels_ext = None

        verify_song(rec)
        song_caches.append(
            {
                "song_id": rec["song_id"],
                "split": rec["split"],
                "capo": max(0, min(7, int(ann.get("capo", 0)))),
                "tuning_hl": tuning_hl,
                "cond_tuning": map_tuning_to_known_conditioning(tuning_hl),
                "effective_open_hl": eff_open_hl,
                "gt_notes": gt_notes,
                "mels_gt": mels_gt,
                "noisy_notes": noisy_notes,
                "mels_noisy": mels_noisy,
                "ext_notes": ext_notes,
                "mels_ext": mels_ext,
                "kong_generated_events": kong_event_count,
                "muscriptor_generated_events": external_event_count,
            }
        )
        if song_cache_path is not None:
            _save_features(
                song_caches[-1], song_cache_path, song_cache_path.parent.name
            )
        if (idx + 1) % 30 == 0 or (idx + 1) == len(records):
            print(
                f"  Cached mel patches for {idx + 1}/{len(records)} songs "
                f"({time.perf_counter() - t0:.1f}s)",
                flush=True,
            )

    if s1_model is not None:
        del s1_model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return song_caches


class CachedAudioFretDataset(Dataset):
    """Fast pre-cached mel + MIDI-to-TAB chunk dataset with SpecAugment support."""

    def __init__(
        self,
        song_caches: list[dict[str, Any]],
        tokenizer: Any,
        *,
        augment: bool = True,
        include_noisy: bool = True,
        max_notes: int = 80,
        stride: int = 45,
        seed: int = 42,
        sources: tuple[str, ...] | None = None,
        matched_only: bool = False,
        require_targets: bool = False,
        supervised_notes_per_chunk: int | None = None,
        synthetic_capo_prob: float = 0.0,
        latent_dir: Path | None = None,
        latent_frame_rate: int = 100,
        latent_context_pre_sec: float = 0.04,
        latent_context_post_sec: float = 0.16,
    ) -> None:
        self.tokenizer = tokenizer
        self.augment = augment
        self.synthetic_capo_prob = float(max(0.0, min(1.0, synthetic_capo_prob)))
        self.rng = random.Random(seed)
        self.pad_id = int(tokenizer.shared_token_to_id["<pad>"])
        self.eos_id = int(tokenizer.shared_token_to_id["<eos>"])
        self.require_targets = require_targets
        self.supervised_notes_per_chunk = supervised_notes_per_chunk
        self.latent_dir = latent_dir
        self.latent_frame_rate = int(latent_frame_rate)
        self.latent_context_pre_sec = float(latent_context_pre_sec)
        self.latent_context_frames = int(
            round(
                (latent_context_pre_sec + latent_context_post_sec)
                * self.latent_frame_rate
            )
        )
        self._latent_cache: dict[str, np.ndarray] = {}
        self.paired_matched_only = (
            matched_only and supervised_notes_per_chunk is not None
        )
        if supervised_notes_per_chunk is not None and not (
            1 <= supervised_notes_per_chunk <= max_notes
        ):
            raise ValueError("Supervised-note budget must fit the context window")
        self.chunks: list[dict[str, Any]] = []

        for song in song_caches:
            if matched_only and supervised_notes_per_chunk is None:
                song = dict(song)
                for notes_key, mels_key in (
                    ("noisy_notes", "mels_noisy"),
                    ("ext_notes", "mels_ext"),
                ):
                    indices = [
                        i
                        for i, note in enumerate(song.get(notes_key, []))
                        if note.get("string") is not None
                        and note.get("fret") is not None
                    ]
                    song[notes_key] = [song[notes_key][i] for i in indices]
                    if song.get(mels_key) is not None:
                        song[mels_key] = song[mels_key][indices]
            for cs, ce in build_rest_split_chunks(
                song["gt_notes"], max_notes=max_notes, stride=stride
            ):
                self.chunks.append(
                    {
                        "song": song,
                        "source": "gt",
                        "start": cs,
                        "end": ce,
                    }
                )
            if include_noisy and song["mels_noisy"] is not None:
                for cs, ce in build_rest_split_chunks(
                    song["noisy_notes"], max_notes=max_notes, stride=stride
                ):
                    self.chunks.append(
                        {
                            "song": song,
                            "source": "noisy",
                            "start": cs,
                            "end": ce,
                        }
                    )
            if include_noisy and song.get("mels_ext") is not None:
                for cs, ce in build_rest_split_chunks(
                    song["ext_notes"], max_notes=max_notes, stride=stride
                ):
                    self.chunks.append(
                        {
                            "song": song,
                            "source": "ext",
                            "start": cs,
                            "end": ce,
                        }
                    )

        if sources is not None:
            if not set(sources).issubset({"gt", "noisy", "ext"}):
                raise ValueError("Unknown AudioFret input source")
            self.chunks = [c for c in self.chunks if c["source"] in sources]
        if supervised_notes_per_chunk is not None:
            retained = []
            for chunk in self.chunks:
                bounds = fixed_target_window(
                    chunk_notes(chunk),
                    0,
                    chunk["end"] - chunk["start"],
                    supervised_notes_per_chunk,
                )
                if bounds is not None and bounds[1] <= max_notes:
                    retained.append(dict(chunk, end=chunk["start"] + bounds[1]))
            self.chunks = retained
        if require_targets:
            self.chunks = [
                c for c in self.chunks if any(map(has_fingering, chunk_notes(c)))
            ]

    def __len__(self) -> int:
        return len(self.chunks)

    def _song_latents(self, song: dict[str, Any]) -> np.ndarray | None:
        """Load one song's cached 100 Hz Layer-19 features (``{song_id}.npz``)."""
        if self.latent_dir is None:
            return None
        song_id = str(song.get("song_id", ""))
        expected = song.get("latent_sha256")
        cache_id = f"{song_id}:{expected}"
        if cache_id in self._latent_cache:
            return self._latent_cache[cache_id]
        cache_file = self.latent_dir / f"{song_id}.npz"
        if not cache_file.is_file():
            raise ValueError(
                f"Missing MuScriptor latent cache for {song_id}: {cache_file}"
            )
        with cache_file.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"Unverified latent features for {song_id}")
            stream.seek(0)
            with np.load(stream, allow_pickle=False) as cached:
                features = np.asarray(cached["features"], dtype=np.float32)
        if (
            features.ndim != 2
            or features.shape[1] != 1024
            or not len(features)
            or not np.isfinite(features).all()
        ):
            raise ValueError(f"Invalid latent features for {song_id}")
        self._latent_cache[cache_id] = features
        return features

    def _slice_latents(
        self, features: np.ndarray, notes: list[dict[str, Any]]
    ) -> torch.Tensor:
        """Slice ``[onset - 0.04s, onset + 0.16s]`` Layer-19 windows per note."""
        n_ctx = int(self.latent_context_frames)
        rate = int(self.latent_frame_rate)
        out = np.zeros((len(notes), n_ctx, int(features.shape[1])), dtype=np.float32)
        for i, note in enumerate(notes):
            onset = float(note.get("start", note.get("onset", 0.0)))
            start = int(round((onset - self.latent_context_pre_sec) * rate))
            src_start = max(0, start)
            src_end = min(int(features.shape[0]), start + n_ctx)
            if src_end > src_start:
                dst_start = src_start - start
                out[i, dst_start : dst_start + (src_end - src_start), :] = features[
                    src_start:src_end
                ]
        return torch.from_numpy(out)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        entry = self.chunks[idx]
        song = entry["song"]
        src = entry["source"]
        if src == "gt":
            all_notes = song["gt_notes"]
            all_mels = song["mels_gt"]
        elif src == "ext":
            all_notes = song["ext_notes"]
            all_mels = song["mels_ext"]
        else:
            all_notes = song["noisy_notes"]
            all_mels = song["mels_noisy"]
        cs, ce = entry["start"], entry["end"]

        if (
            self.augment
            and self.supervised_notes_per_chunk is None
            and (ce - cs) > 20
            and self.rng.random() < 0.5
        ):
            shift = self.rng.randint(0, min(8, (ce - cs) - 12))
            proposed = min(ce - 12, cs + shift)
            if not self.require_targets or any(
                map(has_fingering, all_notes[proposed:ce])
            ):
                cs = proposed

        notes = all_notes[cs:ce]
        mels = all_mels[cs:ce].astype(np.float32, copy=True)
        if self.paired_matched_only:
            indices = [i for i, note in enumerate(notes) if has_fingering(note)]
            notes = [
                dict(notes[i], context_duration_token=_duration_token(notes, i))
                for i in indices
            ]
            mels = mels[indices]

        if self.augment:
            if self.rng.random() < 0.5:
                mels = np.clip(mels + self.rng.uniform(-0.06, 0.06), -1.0, 1.0)
            if self.rng.random() < 0.35:
                f_w = self.rng.randint(2, 6)
                f0 = self.rng.randint(0, max(0, mels.shape[1] - f_w))
                mels[:, f0 : f0 + f_w, :] = 0.0
            if self.rng.random() < 0.30:
                t_w = self.rng.randint(1, 3)
                t0 = self.rng.randint(0, max(0, mels.shape[2] - t_w))
                mels[:, :, t0 : t0 + t_w] = 0.0

        cond_capo = int(song["capo"])
        cond_open = tuple(int(p) + cond_capo for p in song["cond_tuning"])
        eff_open = tuple(int(p) for p in song["effective_open_hl"])
        diffs = [c_p - e_p for c_p, e_p in zip(cond_open, eff_open)]
        pitch_shift = diffs[0] if (len(diffs) == 6 and len(set(diffs)) == 1) else 0
        if self.augment and self.synthetic_capo_prob > 0.0:
            notes, cond_capo = apply_synthetic_capo_augmentation(
                notes,
                cond_capo,
                self.rng,
                prob=self.synthetic_capo_prob,
            )

        enc_tokens, dec_tokens = _build_note_tokens(notes, pitch_shift=pitch_shift)
        prefix = self.tokenizer.build_conditioning_prefix(
            cond_capo, song["cond_tuning"]
        )
        enc_ids = self.tokenizer.encode_encoder_tokens_shared(prefix + enc_tokens)
        dec_ids = self.tokenizer.encode_decoder_tokens_shared(dec_tokens) + [
            self.eos_id
        ]
        for index, note in enumerate(notes):
            if note.get("string") is None or note.get("fret") is None:
                dec_ids[2 * index : 2 * index + 2] = [-100, -100]

        max_enc = 384
        max_dec = 256
        chord_ids = [-1] * len(dec_ids)
        group_of = [-1] * len(notes)
        group_id = 0
        start_i = 0
        while start_i < len(notes):
            end_i = start_i + 1
            while (
                end_i < len(notes)
                and abs(float(notes[end_i]["start"]) - float(notes[start_i]["start"]))
                < 0.02
            ):
                end_i += 1
            if end_i - start_i >= 2:
                for member in range(start_i, end_i):
                    group_of[member] = group_id
                group_id += 1
            start_i = end_i
        for index, note in enumerate(notes):
            if (
                group_of[index] >= 0
                and note.get("string") is not None
                and note.get("fret") is not None
                and 2 * index < len(chord_ids)
            ):
                chord_ids[2 * index] = group_of[index]
        enc_ids = enc_ids[:max_enc]
        dec_ids = dec_ids[:max_dec]
        chord_ids = chord_ids[:max_dec]
        max_audio_notes = min(len(notes), max(1, (len(enc_ids) - 2) // 3))
        mels = mels[:max_audio_notes]
        pitches = np.array(
            [
                max(0, min(127, int(n["pitch"]) + pitch_shift))
                for n in notes[:max_audio_notes]
            ],
            dtype=np.int64,
        )

        item = {
            "input_ids": enc_ids,
            "labels": dec_ids,
            "chord_ids": chord_ids,
            "mels": torch.from_numpy(mels).unsqueeze(1),
            "pitches": torch.from_numpy(pitches),
            "num_notes": max_audio_notes,
            "notes": notes[:max_audio_notes],
            "effective_open_hl": song["effective_open_hl"],
            "source": src,
            "supervised_notes": sum(has_fingering(n) for n in notes[:max_audio_notes]),
        }
        if self.latent_dir is not None:
            item["latents"] = self._slice_latents(
                self._song_latents(song), notes[:max_audio_notes]
            )
        return item


def _collate_audiofret(batch: list[dict[str, Any]], pad_id: int) -> dict[str, Any]:
    max_enc = max(len(b["input_ids"]) for b in batch)
    max_dec = max(len(b["labels"]) for b in batch)
    max_notes = max(b["num_notes"] for b in batch)
    bsz = len(batch)
    n_mels = batch[0]["mels"].shape[2]
    n_frames = batch[0]["mels"].shape[3]

    input_ids = torch.full((bsz, max_enc), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((bsz, max_enc), dtype=torch.long)
    labels = torch.full((bsz, max_dec), -100, dtype=torch.long)
    chord_padded = torch.full((bsz, max_dec), -1, dtype=torch.long)
    mel_padded = torch.zeros((bsz, max_notes, 1, n_mels, n_frames), dtype=torch.float32)
    pitch_padded = torch.zeros((bsz, max_notes), dtype=torch.long)
    latent_padded: torch.Tensor | None = None
    if batch[0].get("latents") is not None:
        n_lat = batch[0]["latents"].shape[1]
        d_lat = batch[0]["latents"].shape[2]
        latent_padded = torch.zeros((bsz, max_notes, n_lat, d_lat), dtype=torch.float32)

    for i, b in enumerate(batch):
        el = len(b["input_ids"])
        dl = len(b["labels"])
        nn_i = b["num_notes"]
        input_ids[i, :el] = torch.tensor(b["input_ids"], dtype=torch.long)
        attention_mask[i, :el] = 1
        labels[i, :dl] = torch.tensor(b["labels"], dtype=torch.long)
        chord_padded[i, :dl] = torch.tensor(b["chord_ids"], dtype=torch.long)
        mel_padded[i, :nn_i] = b["mels"]
        pitch_padded[i, :nn_i] = b["pitches"]
        if latent_padded is not None and b.get("latents") is not None:
            latent_padded[i, :nn_i] = b["latents"]

    collated = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "chord_ids": chord_padded,
        "mel_padded": mel_padded,
        "pitch_padded": pitch_padded,
        "exposure": [
            (b.get("source", "unknown"), b.get("supervised_notes", 0)) for b in batch
        ],
    }
    if latent_padded is not None:
        collated["latents_padded"] = latent_padded
    return collated


def evaluate_audiofret_exact_acc(
    model: Any,
    val_ds: CachedAudioFretDataset,
    tokenizer: Any,
    device: str,
    *,
    max_eval_chunks: int = 80,
) -> dict[str, float]:
    """Compute Val CE loss AND exact constrained-decoding String+Fret accuracy."""
    from fret_t5.constrained_generation import V3ConstrainedProcessor
    from pipeline_utils.string_fret_inference_script import (
        _align_chunk_predictions,
        _build_chord_pitch_groups,
    )
    from transformers import LogitsProcessorList

    model.eval()
    pad_id = val_ds.pad_id
    loader = DataLoader(
        val_ds,
        batch_size=8,
        shuffle=False,
        collate_fn=lambda b: _collate_audiofret(b, pad_id),
    )
    loss_sum = 0.0
    n_steps = 0
    with torch.no_grad():
        for batch in loader:
            inp = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            lbl = batch["labels"].to(device)
            mel = batch["mel_padded"].to(device)
            pit = batch["pitch_padded"].to(device)
            bsz, mn = mel.shape[:2]
            lat = batch.get("latents_padded")
            lat_in = (
                lat.to(device).view(-1, *lat.shape[2:]) if lat is not None else None
            )
            a_emb = (
                model.audio_extractor(
                    mel.view(-1, *mel.shape[2:]), pit.view(-1), latents=lat_in
                )
                if lat_in is not None
                else model.audio_extractor(mel.view(-1, *mel.shape[2:]), pit.view(-1))
            ).view(bsz, mn, -1)
            out = model(
                input_ids=inp,
                attention_mask=mask,
                labels=lbl,
                audio_embeddings=a_emb,
            )
            loss_sum += float(out.loss.item())
            n_steps += 1
    avg_val_loss = loss_sum / max(1, n_steps)

    step = max(1, len(val_ds) // max_eval_chunks)
    eval_indices = list(range(0, len(val_ds), step))[:max_eval_chunks]
    exact_ok = 0
    total_notes = 0
    context_notes = 0

    with torch.no_grad():
        for idx in eval_indices:
            item = val_ds[idx]
            notes = item["notes"]
            eff_open = item["effective_open_hl"]
            inp = torch.tensor([item["input_ids"]], dtype=torch.long, device=device)
            mel = item["mels"].to(device)
            pit = item["pitches"].to(device)
            lat = item.get("latents")
            a_emb = (
                model.audio_extractor(
                    mel, pit, latents=lat.to(device) if lat is not None else None
                )
                if lat is not None
                else model.audio_extractor(mel, pit)
            ).unsqueeze(0)

            target_pitches = [int(n["pitch"]) for n in notes]
            chord_groups = _build_chord_pitch_groups(notes)
            proc = V3ConstrainedProcessor(
                tokenizer,
                target_pitches=target_pitches,
                chord_pitch_groups=chord_groups,
                open_string_pitches=eff_open,
            )
            gen = model.generate(
                input_ids=inp,
                audio_embeddings=a_emb,
                max_length=min(512, len(notes) * 2 + 8),
                num_beams=1,
                do_sample=False,
                eos_token_id=tokenizer.shared_token_to_id["<eos>"],
                pad_token_id=pad_id,
                logits_processor=LogitsProcessorList([proc]),
            )
            dec_toks = tokenizer.shared_to_decoder_tokens(gen[0].cpu().tolist())
            tab_preds: list[tuple[int, int]] = []
            for tok in dec_toks:
                if tok.startswith("TAB<") and tok.endswith(">"):
                    s_s, f_s = tok[4:-1].split(",")
                    tab_preds.append((int(s_s), int(f_s)))
            aligned = _align_chunk_predictions(notes, tab_preds, eff_open)
            for gt_n, (ps, pf) in zip(notes, aligned):
                context_notes += 1
                if gt_n.get("string") is None or gt_n.get("fret") is None:
                    continue
                total_notes += 1
                if int(gt_n["string"]) == int(ps) and int(gt_n["fret"]) == int(pf):
                    exact_ok += 1

    exact_acc = exact_ok / max(1, total_notes)
    return {
        "val_loss": round(avg_val_loss, 4),
        "val_exact_acc": round(exact_acc, 4),
        "eval_notes": total_notes,
        "eval_chunks": len(eval_indices),
        "context_notes": context_notes,
        "matched_coverage": round(total_notes / max(1, context_notes), 6),
    }


def evaluate_audiofret_views(
    model: Any,
    datasets: dict[str, CachedAudioFretDataset],
    tokenizer: Any,
    device: str,
    *,
    max_eval_chunks: int = 120,
) -> dict[str, Any]:
    """Evaluate each input distribution and weight detector accuracies equally."""
    if any(len(dataset) == 0 for dataset in datasets.values()):
        raise ValueError("Validation input distributions cannot be empty")
    per_source = {
        source: evaluate_audiofret_exact_acc(
            model, dataset, tokenizer, device, max_eval_chunks=max_eval_chunks
        )
        for source, dataset in datasets.items()
    }
    selection = (
        ("kong", "muscriptor") if {"kong", "muscriptor"} & datasets.keys() else ("gt",)
    )
    if any(source not in datasets for source in selection):
        raise ValueError("Both detector validation distributions are required")
    return {
        "val_exact_acc": round(
            float(np.mean([per_source[s]["val_exact_acc"] for s in selection])), 6
        ),
        "val_loss": round(
            float(np.mean([per_source[s]["val_loss"] for s in selection])), 6
        ),
        "eval_notes": sum(int(row["eval_notes"]) for row in per_source.values()),
        "eval_chunks": sum(int(row["eval_chunks"]) for row in per_source.values()),
        "selection_sources": list(selection),
        "per_source": per_source,
    }


def interpolate_state_dict(
    sd_pre: dict[str, torch.Tensor], sd_ft: dict[str, torch.Tensor], alpha: float
) -> dict[str, torch.Tensor]:
    """Blend compatible tensors while retaining newly initialized weights."""
    return interpolate_wise_ft(sd_pre, sd_ft, alpha, strict=False, allow_unblended=True)


def state_dicts_identical(
    first: dict[str, torch.Tensor], second: dict[str, torch.Tensor]
) -> bool:
    """Check all tensor values and dtypes before reusing model evaluation evidence."""
    return first.keys() == second.keys() and all(
        first[key].dtype == second[key].dtype and torch.equal(first[key], second[key])
        for key in first
    )


def seed_audiofret_rng(seed: int) -> None:
    """Start optimization independently of cache extraction's random draws."""
    seed_training(seed)


def validate_audiofret_resume(
    state: dict[str, Any], cache_key: dict[str, Any], training_config: dict[str, Any]
) -> None:
    """Reject incompatible resumes before expensive input-cache preparation."""
    if state.get("cache_key") != cache_key:
        raise ValueError("Resume input identity differs from saved training state")
    if state.get("training_config") != training_config:
        raise ValueError("Resume hyperparameters differ from saved training state")
    if set(state.get("rng_state", {})) != {
        "python",
        "numpy",
        "torch",
        "cuda",
        "augmentation",
    }:
        raise ValueError("Resume checkpoint lacks complete AudioFret RNG state")


def save_wise_ft_audiofret(
    pretrained_ckpt: Path,
    finetuned_ckpt: Path,
    out_path: Path,
    *,
    alpha: float = 0.35,
    val_loss: float | None = None,
    val_exact_acc: float | None = None,
) -> Path:
    """Save a WiSE-FT interpolated AudioFret checkpoint preserving pretrained priors."""
    pre = torch.load(str(pretrained_ckpt), map_location="cpu", weights_only=False)
    ft = torch.load(str(finetuned_ckpt), map_location="cpu", weights_only=False)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    _torch_save_atomic(
        {
            "model_state_dict": interpolate_state_dict(
                pre["model_state_dict"], ft["model_state_dict"], alpha
            ),
            "audio_extractor_state_dict": interpolate_state_dict(
                pre["audio_extractor_state_dict"],
                ft["audio_extractor_state_dict"],
                alpha,
            ),
            "epoch": ft.get("epoch", 1),
            "alpha": float(alpha),
            "val_loss": val_loss if val_loss is not None else ft.get("val_loss"),
            "val_exact_acc": (
                val_exact_acc if val_exact_acc is not None else ft.get("val_exact_acc")
            ),
            "model_config": ft.get("model_config"),
        },
        out_path,
    )
    return out_path


def _verified_latent_manifest(
    manifest: list[dict[str, Any]], muscriptor_latent_dir: Path | None
) -> dict[str, str]:
    """Bind each song to its audio, one encoder and the native Layer-19 window contract."""
    latent_manifest: dict[str, str] = {}
    from src.models.crnn_contract import file_sha256
    from src.ml.muscriptor_transcriber import (
        load_tap_audio_mono,
        tap_cache_key,
        verified_tap_features,
    )

    if muscriptor_latent_dir is None:
        raise ValueError("Missing MuScriptor feature directory")
    weights = None
    state = None
    for row in manifest:
        sid = row["song_id"]
        feature_path = muscriptor_latent_dir / f"{sid}.npz"
        if (
            feature_path.resolve().parent != muscriptor_latent_dir.resolve()
            or sid in latent_manifest
        ):
            raise ValueError(f"Invalid or duplicate latent identity: {sid}")
        with feature_path.open("rb") as stream:
            latent_manifest[sid] = hashlib.file_digest(stream, "sha256").hexdigest()
            stream.seek(0)
            with np.load(stream, allow_pickle=False) as artifact:
                if "state_sha256" not in artifact.files:
                    raise ValueError(f"Missing Layer-19 receipt for {sid}")
                key = json.loads(str(artifact["key"]))
                if not isinstance(key, dict) or not isinstance(
                    key.get("model_sha256"), str
                ):
                    raise ValueError(f"Invalid Layer-19 key for {sid}")
                weights = weights or key["model_sha256"]
                state = state or str(artifact["state_sha256"])
                if len(weights) != 64 or any(
                    c not in "0123456789abcdef" for c in weights
                ):
                    raise ValueError("Invalid MuScriptor model digest")
                for field in ("guitar_16k", "guitar_22k"):
                    source = Path(row[field])
                    expected = tap_cache_key(
                        file_sha256(source), weights, 18, 100, 5.0, 16000, None
                    )
                    if key != expected:
                        continue
                    features = verified_tap_features(
                        artifact, expected, state, load_tap_audio_mono(source, 16000)
                    )
                    if (
                        features.shape[1] != 1024
                        or file_sha256(source) != expected["audio_sha256"]
                    ):
                        raise ValueError(f"Invalid Layer-19 features for {sid}")
                    break
                else:
                    raise ValueError(f"Mismatched Layer-19 features for {sid}")
            stream.seek(0)
            if (
                hashlib.file_digest(stream, "sha256").hexdigest()
                != latent_manifest[sid]
            ):
                raise ValueError(f"Layer-19 archive changed during admission for {sid}")
    return latent_manifest


def train_audiofret(
    corpus_dir: Path,
    pretrained_ckpt: Path,
    out_dir: Path,
    *,
    stage1_ckpt: Path | None = None,
    stage1_summary: Path | None = None,
    external_midi_dir: Path | None = None,
    validate_detector_inputs: bool = False,
    preserve_detector_context: bool = False,
    train_matched_only: bool = False,
    max_train_chunks: int | None = None,
    balanced_supervised_notes: int | None = None,
    analysis_min_duration: float = 0.0,
    epochs: int = 18,
    batch_size: int = 12,
    grad_accum: int = 1,
    lr_t5: float = 2e-5,
    lr_cnn: float = 1.5e-4,
    patience: int = 5,
    wise_alpha: float = 0.35,
    playability_aux_weight: float = 0.15,
    seed: int = 42,
    resume: bool = False,
    pause_file: Path | None = None,
    mel_cache_path: Path | None = None,
    force_gpu_lock: bool = False,
    synthetic_capo_prob: float = 0.0,
    use_muscriptor_latents: bool = False,
    muscriptor_latent_dir: Path | None = None,
) -> dict[str, Any]:
    """Fine-tune AudioConditionedFretT5 on guitar corpus train split and validate Exact SF accuracy."""
    if (
        not math.isfinite(float(playability_aux_weight))
        or float(playability_aux_weight) < 0.0
    ):
        raise ValueError("playability_aux_weight must be finite and nonnegative")
    if use_muscriptor_latents and (
        muscriptor_latent_dir is None or not muscriptor_latent_dir.is_dir()
    ):
        raise ValueError(
            "use_muscriptor_latents requires an existing --muscriptor-latent-dir "
            "of per-song {song_id}.npz Layer-19 caches"
        )
    if not 0 <= synthetic_capo_prob <= 1:
        raise ValueError("Synthetic capo probability must be in [0, 1]")
    if use_muscriptor_latents:
        from src.ml.tart_audiofret import AudioConditionedFretT5, AudioFeatureConfig
    else:
        from fret_t5.audio_conditioned_model import AudioConditionedFretT5
        from fret_t5.audio_features import AudioFeatureConfig
    from fret_t5.tokenization import DEFAULT_CONDITIONING_TUNINGS, MidiTabTokenizerV3
    from transformers import T5Config, T5ForConditionalGeneration

    device = "cuda" if torch.cuda.is_available() else "cpu"
    with ExitStack() as session:
        return _train_audiofret(
            force_gpu_lock=force_gpu_lock,
            session=session,
            corpus_dir=corpus_dir,
            pretrained_ckpt=pretrained_ckpt,
            out_dir=out_dir,
            device=device,
            stage1_ckpt=stage1_ckpt,
            stage1_summary=stage1_summary,
            external_midi_dir=external_midi_dir,
            validate_detector_inputs=validate_detector_inputs,
            preserve_detector_context=preserve_detector_context,
            train_matched_only=train_matched_only,
            max_train_chunks=max_train_chunks,
            balanced_supervised_notes=balanced_supervised_notes,
            analysis_min_duration=analysis_min_duration,
            epochs=epochs,
            batch_size=batch_size,
            grad_accum=grad_accum,
            lr_t5=lr_t5,
            lr_cnn=lr_cnn,
            patience=patience,
            wise_alpha=wise_alpha,
            playability_aux_weight=playability_aux_weight,
            seed=seed,
            resume=resume,
            pause_file=pause_file,
            mel_cache_path=mel_cache_path,
            synthetic_capo_prob=synthetic_capo_prob,
            T5Config=T5Config,
            T5ForConditionalGeneration=T5ForConditionalGeneration,
            AudioConditionedFretT5=AudioConditionedFretT5,
            AudioFeatureConfig=AudioFeatureConfig,
            DEFAULT_CONDITIONING_TUNINGS=DEFAULT_CONDITIONING_TUNINGS,
            MidiTabTokenizerV3=MidiTabTokenizerV3,
            use_muscriptor_latents=use_muscriptor_latents,
            muscriptor_latent_dir=muscriptor_latent_dir,
        )


def _train_audiofret(
    *,
    force_gpu_lock: bool,
    session: ExitStack,
    corpus_dir: Path,
    pretrained_ckpt: Path,
    out_dir: Path,
    device: str,
    stage1_ckpt: Path | None,
    stage1_summary: Path | None,
    external_midi_dir: Path | None,
    validate_detector_inputs: bool,
    preserve_detector_context: bool,
    train_matched_only: bool,
    max_train_chunks: int | None,
    balanced_supervised_notes: int | None,
    analysis_min_duration: float,
    epochs: int,
    batch_size: int,
    grad_accum: int,
    lr_t5: float,
    lr_cnn: float,
    patience: int,
    wise_alpha: float,
    playability_aux_weight: float,
    seed: int,
    resume: bool,
    pause_file: Path | None,
    mel_cache_path: Path | None,
    synthetic_capo_prob: float,
    T5Config: Any,
    T5ForConditionalGeneration: Any,
    AudioConditionedFretT5: Any,
    AudioFeatureConfig: Any,
    DEFAULT_CONDITIONING_TUNINGS: Any,
    MidiTabTokenizerV3: Any,
    use_muscriptor_latents: bool = False,
    muscriptor_latent_dir: Path | None = None,
) -> dict[str, Any]:
    if preserve_detector_context and not validate_detector_inputs:
        raise ValueError("Full context requires both detector distributions")
    if preserve_detector_context and analysis_min_duration != DETECTOR_ANALYSIS_MIN_SEC:
        raise ValueError("Detector-context training requires a 0.06 s analysis minimum")
    if train_matched_only and not preserve_detector_context:
        raise ValueError("Matched control requires full-context validation")
    if max_train_chunks is not None and max_train_chunks < 1:
        raise ValueError("Training chunk cap must be positive")
    if balanced_supervised_notes is not None and (
        not preserve_detector_context
        or max_train_chunks is None
        or max_train_chunks < 3
        or max_train_chunks % 3
        or not 1 <= balanced_supervised_notes <= 80
    ):
        raise ValueError(
            "Balanced exposure requires full context, 1-80 targets and a chunk cap divisible by three"
        )
    state_ckpt_path, best_ckpt_path = training_checkpoints(
        "audiofret", out_dir, resume=resume
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "audiofret_training_summary.json"
    resolved_mel_cache = (
        mel_cache_path if mel_cache_path is not None else (out_dir / "mel_cache.pt")
    )

    tokenizer = MidiTabTokenizerV3.load(str(DEFAULT_TOKENIZER_DIR))
    tokenizer.ensure_conditioning_tokens(
        capo_values=tuple(range(8)),
        tuning_options=DEFAULT_CONDITIONING_TUNINGS,
    )
    tab_token_info = build_tab_token_table(tokenizer.shared_token_to_id)

    pretrained_digest = sha256(pretrained_ckpt)
    ck = torch.load(str(pretrained_ckpt), map_location="cpu", weights_only=False)
    pre_t5_sd = ck["model_state_dict"]
    pre_ae_sd = ck.get("audio_extractor_state_dict")
    vocab_size = (
        pre_t5_sd["shared.weight"].shape[0]
        if "shared.weight" in pre_t5_sd
        else pre_t5_sd["encoder.embed_tokens.weight"].shape[0]
    )
    has_gated = any("wi_0" in k for k in pre_t5_sd)
    ffn_type = "gated-gelu" if has_gated else "relu"

    hf_config = T5Config(
        vocab_size=vocab_size,
        d_model=256,
        d_ff=1024,
        num_layers=6,
        num_heads=8,
        dropout_rate=0.1,
        feed_forward_proj=ffn_type,
        is_encoder_decoder=True,
        decoder_start_token_id=tokenizer.shared_token_to_id.get("<sos>", 0),
        eos_token_id=tokenizer.shared_token_to_id["<eos>"],
        pad_token_id=tokenizer.shared_token_to_id["<pad>"],
    )
    if use_muscriptor_latents:
        audio_config = AudioFeatureConfig(
            embedding_dim=256, use_muscriptor_latents=True
        )
    else:
        audio_config = AudioFeatureConfig(embedding_dim=256)

    manifest_bytes = (corpus_dir / "corpus_manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    if any(r.get("split") not in {"train", "val"} for r in manifest):
        raise ValueError("Training manifests may contain only train/val songs")
    train_artists = {r["artist_key"] for r in manifest if r["split"] == "train"}
    val_artists = {r["artist_key"] for r in manifest if r["split"] == "val"}
    if not train_artists or not val_artists or train_artists & val_artists:
        raise ValueError(
            "Training and validation artists must be nonempty and disjoint"
        )
    if validate_detector_inputs:
        if (
            stage1_ckpt is None
            or not stage1_ckpt.is_file()
            or external_midi_dir is None
        ):
            raise ValueError(
                "Detector validation requires Kong weights and external MIDIs"
            )
        missing = [
            r["song_id"]
            for r in manifest
            if not (external_midi_dir / f"{r['song_id']}.mid").is_file()
        ]
        if missing:
            raise ValueError(f"Missing detector MIDI inputs: {missing[:10]}")
    s1_th: dict[str, float] = {}
    if stage1_summary is not None and stage1_summary.is_file():
        s1_meta = json.loads(stage1_summary.read_text(encoding="utf-8"))
        s1_th = s1_meta.get("calibrated_thresholds", {})

    sources = {
        row["song_id"]: song_input_digests(
            row, external_midi_dir, validate_detector_inputs
        )
        for row in manifest
    }
    if len(sources) != len(manifest):
        raise ValueError("Duplicate AudioFret song identity")
    for row in manifest:
        audiofret_labels(json.loads(Path(row["annotations"]).read_bytes()))

    cache_key = {
        "version": 4,
        "preserve_detector_context": preserve_detector_context,
        "trainer_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "validate_detector_inputs": validate_detector_inputs,
        "analysis_min_duration": analysis_min_duration,
        "duration_policy_sha256": hashlib.sha256(
            (REPO_ROOT / "src/ml/note_duration_policy.py").read_bytes()
        ).hexdigest(),
        "source_fingerprints": sources,
        "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "stage1_sha256": sha256(stage1_ckpt) if stage1_ckpt else None,
        "song_ids": [str(r.get("song_id")) for r in manifest],
        "splits": [str(r.get("split")) for r in manifest],
        "stage1_ckpt": str(stage1_ckpt.resolve())
        if stage1_ckpt and stage1_ckpt.is_file()
        else "",
        "stage1_mtime": round(stage1_ckpt.stat().st_mtime, 1)
        if stage1_ckpt and stage1_ckpt.is_file()
        else 0.0,
        "stage1_thresholds": {str(k): float(v) for k, v in sorted(s1_th.items())},
        "external_midi_dir": str(external_midi_dir.resolve())
        if external_midi_dir and external_midi_dir.is_dir()
        else "",
        "external_midi_count": len(list(external_midi_dir.glob("*.mid")))
        if external_midi_dir and external_midi_dir.is_dir()
        else 0,
    }
    latent_manifest = (
        _verified_latent_manifest(manifest, muscriptor_latent_dir)
        if use_muscriptor_latents
        else {}
    )
    training_config = {
        **({"latent_manifest": latent_manifest} if use_muscriptor_latents else {}),
        "pretrained_sha256": pretrained_digest,
        "synthetic_capo_prob": synthetic_capo_prob,
        "tokenizer_sha256": hashlib.sha256(
            json.dumps(tokenizer.shared_token_to_id, sort_keys=True).encode()
        ).hexdigest(),
        "corpus": fitting_identity(manifest, "guitar_22k"),
        "epochs": epochs,
        "batch_size": batch_size,
        **({"grad_accum": grad_accum} if grad_accum != 1 else {}),
        "lr_t5": lr_t5,
        "lr_cnn": lr_cnn,
        "patience": patience,
        "wise_alpha": wise_alpha,
        "playability_aux_weight": float(playability_aux_weight),
        "seed": seed,
        "train_matched_only": train_matched_only,
        "max_train_chunks": max_train_chunks,
        "balanced_supervised_notes": balanced_supervised_notes,
        "training_window_policy": 2,
        "exposure_policy_sha256": hashlib.sha256(
            (REPO_ROOT / "src/training/audiofret_exposure.py").read_bytes()
        ).hexdigest(),
    }
    resume_state = None
    if resume:
        resume_state = load_resume_state(
            state_ckpt_path, best_ckpt_path, training_config
        )
        validate_audiofret_resume(resume_state, cache_key, training_config)

    def verify_inputs() -> None:
        if (
            sha256(pretrained_ckpt) != pretrained_digest
            or (
                stage1_ckpt is not None
                and sha256(stage1_ckpt) != cache_key["stage1_sha256"]
            )
            or sha256(corpus_dir / "corpus_manifest.json")
            != cache_key["manifest_sha256"]
        ):
            raise ValueError("AudioFret training inputs changed after admission")
        for row in manifest:
            if (
                song_input_digests(row, external_midi_dir, validate_detector_inputs)
                != sources[row["song_id"]]
            ):
                raise ValueError(f"AudioFret inputs changed for {row['song_id']}")

    verify_inputs()
    if device == "cuda":
        session.enter_context(
            ManagedTrainingSession("audiofret_train", force=force_gpu_lock)
        )
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    seed_audiofret_rng(seed)
    caches: list[dict[str, Any]] | None = None
    if resolved_mel_cache.is_file():
        try:
            loaded_cache = _load_features(
                resolved_mel_cache,
                hashlib.sha256(
                    json.dumps(cache_key, sort_keys=True).encode()
                ).hexdigest(),
            )
            if loaded_cache.get("cache_key") == cache_key:
                caches = loaded_cache["caches"]
                print(
                    f"Loaded cached mel patches for {len(caches)} songs from "
                    f"{resolved_mel_cache}",
                    flush=True,
                )
        except Exception:
            caches = None

    if caches is None:
        cache_identity = hashlib.sha256(
            json.dumps(cache_key, sort_keys=True).encode()
        ).hexdigest()
        caches = _extract_song_mel_cache(
            manifest,
            audio_config,
            stage1_ckpt=stage1_ckpt,
            stage1_thresholds=s1_th,
            external_midi_dir=external_midi_dir,
            validate_detector_inputs=validate_detector_inputs,
            preserve_detector_context=preserve_detector_context,
            analysis_min_duration=analysis_min_duration,
            song_cache_dir=out_dir / "song_cache" / cache_identity,
            expected_sources=sources,
            expected_stage1_sha256=cache_key["stage1_sha256"],
            device=device,
        )
        if preserve_detector_context:
            validate_detector_context_cache(
                caches, analysis_min_duration=analysis_min_duration
            )
        verify_inputs()
        _save_features(
            {"cache_key": cache_key, "caches": caches},
            resolved_mel_cache,
            cache_identity,
        )
        print(f"Saved disk mel cache -> {resolved_mel_cache}", flush=True)
    elif preserve_detector_context:
        validate_detector_context_cache(
            caches, analysis_min_duration=analysis_min_duration
        )

    if [(c["song_id"], c["split"]) for c in caches] != [
        (r["song_id"], r["split"]) for r in manifest
    ]:
        raise ValueError("Cached AudioFret songs do not match the admitted split")
    if use_muscriptor_latents:
        for cache in caches:
            cache["latent_sha256"] = latent_manifest[cache["song_id"]]
    train_caches = [c for c in caches if c["split"] == "train"]
    val_caches = [c for c in caches if c["split"] == "val"]

    train_ds = CachedAudioFretDataset(
        train_caches,
        tokenizer,
        augment=True,
        include_noisy=True,
        seed=seed,
        matched_only=train_matched_only,
        require_targets=True,
        supervised_notes_per_chunk=balanced_supervised_notes,
        synthetic_capo_prob=synthetic_capo_prob,
        latent_dir=muscriptor_latent_dir if use_muscriptor_latents else None,
    )
    if balanced_supervised_notes is not None:
        train_ds.chunks = balance_training_chunks(
            train_ds.chunks, max_train_chunks, seed
        )
    elif max_train_chunks is not None and len(train_ds) > max_train_chunks:
        indices = sorted(
            random.Random(seed).sample(range(len(train_ds)), max_train_chunks)
        )
        train_ds.chunks = [train_ds.chunks[i] for i in indices]
    if not len(train_ds):
        raise ValueError("No supervised training windows remain")
    if preserve_detector_context and not train_matched_only:
        require_unmatched_training_windows(train_ds.chunks)
    _write_json_atomic(
        out_dir / "training_exposure.json", exposure_summary(train_ds.chunks)
    )
    val_ds = CachedAudioFretDataset(
        val_caches,
        tokenizer,
        augment=False,
        include_noisy=False,
        seed=seed + 1,
        latent_dir=muscriptor_latent_dir if use_muscriptor_latents else None,
    )
    val_datasets = {"gt": val_ds}
    if validate_detector_inputs:
        for label, source in (("kong", "noisy"), ("muscriptor", "ext")):
            val_datasets[label] = CachedAudioFretDataset(
                val_caches,
                tokenizer,
                augment=False,
                include_noisy=True,
                seed=seed + 1,
                sources=(source,),
                latent_dir=muscriptor_latent_dir if use_muscriptor_latents else None,
            )
            if not len(val_datasets[label]):
                raise ValueError(f"Empty {label} validation input distribution")
    coverage = [
        {
            "song_id": c["song_id"],
            "split": c["split"],
            "gt_notes": len(c["gt_notes"]),
            "kong_matched_notes": sum(
                n.get("string") is not None for n in c["noisy_notes"]
            ),
            "kong_context_notes": len(c["noisy_notes"]),
            "muscriptor_matched_notes": sum(
                n.get("string") is not None for n in c.get("ext_notes", [])
            ),
            "muscriptor_context_notes": len(c.get("ext_notes", [])),
            "kong_generated_events": c.get("kong_generated_events"),
            "muscriptor_generated_events": c.get("muscriptor_generated_events"),
        }
        for c in caches
    ]
    _write_json_atomic(out_dir / "input_coverage.json", coverage)
    eval_chunks_cap = 120 if len(val_ds) > 200 else 80
    print(
        f"AudioFret Dataset: {len(train_ds)} train chunks ({len(train_caches)} songs), "
        f"{len(val_ds)} val chunks ({len(val_caches)} songs)",
        flush=True,
    )

    pad_id = int(tokenizer.shared_token_to_id["<pad>"])
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=(device == "cuda"),
        collate_fn=lambda b: _collate_audiofret(b, pad_id),
    )

    model: Any = None
    optimizer: Any = None
    scheduler: Any = None
    try:
        seed_audiofret_rng(seed)
        t5 = T5ForConditionalGeneration(hf_config)
        t5.load_state_dict(pre_t5_sd, strict=False)
        model = AudioConditionedFretT5(t5, audio_config)
        if pre_ae_sd is not None:
            model.audio_extractor.load_state_dict(
                pre_ae_sd, strict=not use_muscriptor_latents
            )
        model.to(device)

        optimizer = torch.optim.AdamW(
            [
                {"params": list(model.t5_model.parameters()), "lr": lr_t5},
                {"params": list(model.audio_extractor.parameters()), "lr": lr_cnn},
            ],
            weight_decay=0.01,
        )
        steps_per_epoch = (len(train_loader) + grad_accum - 1) // grad_accum
        total_steps = max(1, epochs * steps_per_epoch)
        warmup_steps = max(1, steps_per_epoch)

        def _lr_lambda(step: int) -> float:
            if step < warmup_steps:
                return float(step + 1) / float(warmup_steps)
            prog = float(step - warmup_steps) / float(
                max(1, total_steps - warmup_steps)
            )
            return 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)

        start_epoch = 1
        train_finished = False
        if resume_state is not None:
            st = resume_state
            model.t5_model.load_state_dict(st["model_state_dict"], strict=True)
            model.audio_extractor.load_state_dict(
                st["audio_extractor_state_dict"], strict=True
            )
            optimizer.load_state_dict(st["optimizer"])
            scheduler.load_state_dict(st["scheduler"])
            start_epoch = int(st["epoch"]) + 1
            best_acc = float(st["best_acc"])
            best_val_metrics = dict(st["best_val_metrics"])
            best_epoch = int(st["best_epoch"])
            no_improve = int(st["no_improve"])
            history = list(st["history"])
            base_val = dict(st["base_val"])
            train_finished = bool(st.get("train_finished", False))
            best_file = BestCheckpoint(best_ckpt_path, st["best_checkpoint_sha256"])
            restore_audiofret_rng(st.get("rng_state", {}), train_ds.rng)
            print(
                f"[Resume] Restored AudioFret epoch {st['epoch']}/{epochs} "
                f"(best Exact={best_acc:.4f}, no_improve={no_improve}, "
                f"finished={train_finished})",
                flush=True,
            )
        else:
            base_val = evaluate_audiofret_views(
                model, val_datasets, tokenizer, device, max_eval_chunks=eval_chunks_cap
            )
            print(f"[Epoch 00 Pretrained] {base_val}", flush=True)
            best_acc = base_val["val_exact_acc"]
            best_val_metrics = base_val
            best_epoch = 0
            _torch_save_atomic(
                {
                    "model_state_dict": model.t5_model.state_dict(),
                    "audio_extractor_state_dict": model.audio_extractor.state_dict(),
                    "epoch": 0,
                    "val_loss": base_val["val_loss"],
                    "val_exact_acc": base_val["val_exact_acc"],
                    "model_config": None,
                },
                best_ckpt_path,
            )
            best_file = BestCheckpoint(best_ckpt_path, sha256(best_ckpt_path))
            history = [{"epoch": 0, "train_loss": None, **base_val}]
            no_improve = 0

        if not train_finished:
            for epoch in range(start_epoch, epochs + 1):
                if pause_file is not None and pause_file.exists():
                    print(
                        f"Pause sentinel detected ({pause_file}); pausing AudioFret "
                        f"before epoch {epoch}/{epochs}.",
                        flush=True,
                    )
                    return {
                        "paused": True,
                        "last_epoch": epoch - 1,
                        "best_epoch": best_epoch,
                        "best_val": best_val_metrics,
                        "state_checkpoint": str(state_ckpt_path),
                    }

                t0 = time.perf_counter()
                model.train()
                loss_sum = 0.0
                aux_loss_sum = 0.0
                n_batches = 0
                epoch_exposure: dict[str, int] = {}

                optimizer.zero_grad(set_to_none=True)
                for batch in train_loader:
                    for source, count in batch["exposure"]:
                        if count < 1:
                            raise ValueError(
                                "Target-free training sample after augmentation"
                            )
                        epoch_exposure[source] = epoch_exposure.get(source, 0) + count
                    inp = batch["input_ids"].to(device, non_blocking=True)
                    mask = batch["attention_mask"].to(device, non_blocking=True)
                    lbl = batch["labels"].to(device, non_blocking=True)
                    chord = batch["chord_ids"].to(device, non_blocking=True)
                    mel = batch["mel_padded"].to(device, non_blocking=True)
                    pit = batch["pitch_padded"].to(device, non_blocking=True)
                    bsz, mn = mel.shape[:2]
                    lat = batch.get("latents_padded")
                    lat_in = (
                        lat.to(device, non_blocking=True).view(-1, *lat.shape[2:])
                        if lat is not None
                        else None
                    )

                    with torch.amp.autocast(
                        "cuda", dtype=torch.bfloat16, enabled=(device == "cuda")
                    ):
                        a_emb = (
                            model.audio_extractor(
                                mel.view(-1, *mel.shape[2:]),
                                pit.view(-1),
                                latents=lat_in,
                            )
                            if lat_in is not None
                            else model.audio_extractor(
                                mel.view(-1, *mel.shape[2:]), pit.view(-1)
                            )
                        ).view(bsz, mn, -1)
                        out = model(
                            input_ids=inp,
                            attention_mask=mask,
                            labels=lbl,
                            audio_embeddings=a_emb,
                        )
                        loss = out.loss
                        if playability_aux_weight > 0:
                            aux_loss, aux_components = _audiofret_playability_aux_loss(
                                out.logits,
                                lbl,
                                chord,
                                tab_token_info,
                                playability_aux_weight,
                            )
                            loss = loss + aux_loss
                            aux_loss_sum += sum(aux_components.values())
                    group_start = n_batches // grad_accum * grad_accum
                    group_size = min(grad_accum, len(train_loader) - group_start)
                    (loss / group_size).backward()
                    loss_sum += float(loss.item())
                    n_batches += 1
                    if n_batches == group_start + group_size:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        optimizer.step()
                        scheduler.step()
                        optimizer.zero_grad(set_to_none=True)
                    if n_batches % 200 == 0:
                        print(
                            f"[Epoch {epoch:02d}/{epochs}] batch {n_batches}/{len(train_loader)} "
                            f"running_train_loss={loss_sum / n_batches:.4f} "
                            f"elapsed={time.perf_counter() - t0:.1f}s",
                            flush=True,
                        )

                avg_train = loss_sum / max(1, n_batches)
                val_m = evaluate_audiofret_views(
                    model,
                    val_datasets,
                    tokenizer,
                    device,
                    max_eval_chunks=eval_chunks_cap,
                )
                dt = time.perf_counter() - t0
                cur_lr = optimizer.param_groups[0]["lr"]
                print(
                    f"[Epoch {epoch:02d}/{epochs}] train_loss={avg_train:.4f} lr={cur_lr:.2e} ({dt:.1f}s) | "
                    f"val_loss={val_m['val_loss']:.4f} | Val Exact String+Fret={val_m['val_exact_acc']:.4f} "
                    f"({val_m['eval_notes']} notes)",
                    flush=True,
                )
                history.append(
                    {
                        "epoch": epoch,
                        "train_loss": round(avg_train, 5),
                        "playability_aux_loss": round(
                            aux_loss_sum / max(1, n_batches), 5
                        ),
                        "supervised_notes_by_source": epoch_exposure,
                        **val_m,
                    }
                )

                if val_m["val_exact_acc"] > best_acc + 1e-4:
                    best_acc = val_m["val_exact_acc"]
                    best_val_metrics = val_m
                    best_epoch = epoch
                    best_file.stage(
                        {
                            "model_state_dict": model.t5_model.state_dict(),
                            "audio_extractor_state_dict": model.audio_extractor.state_dict(),
                            "epoch": epoch,
                            "val_loss": val_m["val_loss"],
                            "val_exact_acc": val_m["val_exact_acc"],
                            "model_config": None,
                        },
                    )
                    print(
                        f"  -> Saved new best AudioFret checkpoint (epoch={epoch}, Exact={best_acc:.4f})",
                        flush=True,
                    )
                    no_improve = 0
                else:
                    no_improve += 1

                stop_early = no_improve >= patience
                train_finished = stop_early or (epoch >= epochs)
                _torch_save_atomic(
                    {
                        "epoch": epoch,
                        "model_state_dict": model.t5_model.state_dict(),
                        "audio_extractor_state_dict": model.audio_extractor.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict(),
                        "best_acc": best_acc,
                        "best_val_metrics": best_val_metrics,
                        "best_epoch": best_epoch,
                        "no_improve": no_improve,
                        "history": history,
                        "base_val": base_val,
                        "train_finished": train_finished,
                        "cache_key": cache_key,
                        "training_config": training_config,
                        "rng_state": capture_audiofret_rng(train_ds.rng),
                        "best_checkpoint_sha256": best_file.digest,
                        "previous_best_sha256": best_file.previous,
                    },
                    state_ckpt_path,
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
                        f"Pause sentinel detected ({pause_file}); saved resumable "
                        f"AudioFret state after epoch {epoch}/{epochs}.",
                        flush=True,
                    )
                    return {
                        "paused": True,
                        "last_epoch": epoch,
                        "best_epoch": best_epoch,
                        "best_val": best_val_metrics,
                        "state_checkpoint": str(state_ckpt_path),
                    }

        wise_ckpt_path: Path | None = None
        best_wise_ckpt_path = out_dir / "best_audiofret_wise.pt"
        wise_sweep: list[dict[str, Any]] = []
        best_sweep_alpha = 1.0
        best_sweep_metrics = best_val_metrics
        unchanged_best = False
        wise_decoding_evaluations = 0

        best_file.verify()
        if best_ckpt_path.is_file():
            ft_ck = torch.load(
                str(best_ckpt_path), map_location="cpu", weights_only=False
            )
            ft_t5_sd = ft_ck["model_state_dict"]
            ft_ae_sd = ft_ck["audio_extractor_state_dict"]
            unchanged_best = (
                pre_ae_sd is not None
                and state_dicts_identical(pre_t5_sd, ft_t5_sd)
                and state_dicts_identical(pre_ae_sd, ft_ae_sd)
            )
            sweep_alphas = sorted({0.0, 0.25, float(wise_alpha), 0.50, 0.70, 1.0})
            print("\nEvaluating AudioFret WiSE-FT sweep on Val split...", flush=True)
            best_nonzero_acc = -1.0
            for alpha in sweep_alphas:
                if unchanged_best or abs(alpha) < 1e-6:
                    m = dict(base_val)
                elif abs(alpha - 1.0) < 1e-6:
                    m = dict(best_val_metrics)
                else:
                    wise_decoding_evaluations += 1
                    blend_t5 = interpolate_state_dict(pre_t5_sd, ft_t5_sd, alpha)
                    blend_ae = (
                        interpolate_state_dict(pre_ae_sd, ft_ae_sd, alpha)
                        if pre_ae_sd is not None
                        else ft_ae_sd
                    )
                    model.t5_model.load_state_dict(blend_t5, strict=False)
                    model.audio_extractor.load_state_dict(
                        blend_ae, strict=not use_muscriptor_latents
                    )
                    model.to(device).eval()
                    m = evaluate_audiofret_views(
                        model,
                        val_datasets,
                        tokenizer,
                        device,
                        max_eval_chunks=eval_chunks_cap,
                    )
                row = {"alpha": round(alpha, 2), **m}
                wise_sweep.append(row)
                print(
                    f"  [AudioFret WiSE alpha={alpha:.2f}] "
                    f"val_loss={m['val_loss']:.4f} Exact={m['val_exact_acc']:.4f}",
                    flush=True,
                )
                if alpha > 0.0 and float(m["val_exact_acc"]) > best_nonzero_acc:
                    best_nonzero_acc = float(m["val_exact_acc"])
                    best_sweep_alpha = alpha
                    best_sweep_metrics = m

            if 0.0 < wise_alpha < 1.0:
                tag = int(round(wise_alpha * 100))
                wise_ckpt_path = out_dir / f"audiofret_wise{tag}.pt"
                w_row = next(
                    (r for r in wise_sweep if abs(r["alpha"] - wise_alpha) < 1e-3),
                    {},
                )
                save_wise_ft_audiofret(
                    pretrained_ckpt,
                    best_ckpt_path,
                    wise_ckpt_path,
                    alpha=wise_alpha,
                    val_loss=w_row.get("val_loss"),
                    val_exact_acc=w_row.get("val_exact_acc"),
                )
                print(
                    f"Saved WiSE-FT AudioFret (alpha={wise_alpha:.2f}) -> {wise_ckpt_path}",
                    flush=True,
                )

            save_wise_ft_audiofret(
                pretrained_ckpt,
                best_ckpt_path,
                best_wise_ckpt_path,
                alpha=best_sweep_alpha,
                val_loss=best_sweep_metrics.get("val_loss"),
                val_exact_acc=best_sweep_metrics.get("val_exact_acc"),
            )
            print(
                f"Saved Best Val WiSE-FT AudioFret (alpha={best_sweep_alpha:.2f}) "
                f"-> {best_wise_ckpt_path}",
                flush=True,
            )

        summary = {
            "paused": False,
            "checkpoint": str(best_ckpt_path),
            "wise_checkpoint": str(wise_ckpt_path) if wise_ckpt_path else None,
            "best_wise_checkpoint": str(best_wise_ckpt_path),
            "wise_alpha": float(wise_alpha),
            "playability_aux_weight": float(playability_aux_weight),
            "best_wise_alpha": float(best_sweep_alpha),
            "pretrained_checkpoint": str(pretrained_ckpt),
            "stage1_checkpoint_used": str(stage1_ckpt) if stage1_ckpt else None,
            "cache_key": cache_key,
            "training_config": training_config,
            "validation_sources": list(val_datasets),
            "train_songs": len(train_caches),
            "val_songs": len(val_caches),
            "train_chunks": len(train_ds),
            "val_chunks": len(val_ds),
            "pretrained_val": base_val,
            "best_epoch": best_epoch,
            "best_val": best_val_metrics,
            "best_wise_val": best_sweep_metrics,
            "wise_sweep": wise_sweep,
            "wise_reused_unchanged_model": unchanged_best,
            "wise_decoding_evaluations": wise_decoding_evaluations,
            "history": history,
        }
        _write_json_atomic(summary_path, summary)
        return summary
    finally:
        del model, optimizer, scheduler
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def main() -> None:
    """CLI entry point for AudioFret guitar corpus fine-tuning."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus-dir", type=Path, default=DEFAULT_CORPUS_DIR)
    parser.add_argument("--pretrained", type=Path, default=DEFAULT_PRETRAINED_AUDIOFRET)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--stage1-ckpt", type=Path, default=None)
    parser.add_argument("--stage1-summary", type=Path, default=None)
    parser.add_argument("--external-midi-dir", type=Path, default=None)
    parser.add_argument("--validate-detector-inputs", action="store_true")
    parser.add_argument("--preserve-detector-context", action="store_true")
    parser.add_argument("--train-matched-only", action="store_true")
    parser.add_argument("--balanced-supervised-notes", type=int, default=None)
    parser.add_argument("--max-train-chunks", type=int)
    parser.add_argument("--analysis-min-duration", type=float, default=0.0)
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--lr-t5", type=float, default=2e-5)
    parser.add_argument("--lr-cnn", type=float, default=1.5e-4)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--wise-alpha", type=float, default=0.35)
    parser.add_argument(
        "--playability-aux-weight",
        type=float,
        default=0.15,
        help="Weight of the T-R26-2 differentiable playability priors (0 disables)",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--pause-file", type=Path, default=None)
    parser.add_argument("--mel-cache", type=Path, default=None)
    parser.add_argument("--synthetic-capo-prob", type=float, default=0.0)
    parser.add_argument("--force-gpu-lock", action="store_true")
    parser.add_argument(
        "--use-muscriptor-latents",
        action="store_true",
        help="Condition per-note embeddings on frozen MuScriptor Layer-19 "
        "context latents ([onset - 0.04s, onset + 0.16s] at 100 Hz)",
    )
    parser.add_argument(
        "--muscriptor-latent-dir",
        type=Path,
        default=None,
        help="Directory of per-song {song_id}.npz Layer-19 feature caches",
    )
    args = parser.parse_args()
    if args.use_muscriptor_latents and args.muscriptor_latent_dir is None:
        parser.error("--use-muscriptor-latents requires --muscriptor-latent-dir")
    summary = train_audiofret(
        args.corpus_dir,
        args.pretrained,
        args.out_dir,
        stage1_ckpt=args.stage1_ckpt,
        stage1_summary=args.stage1_summary,
        external_midi_dir=args.external_midi_dir,
        validate_detector_inputs=args.validate_detector_inputs,
        preserve_detector_context=args.preserve_detector_context,
        train_matched_only=args.train_matched_only,
        max_train_chunks=args.max_train_chunks,
        balanced_supervised_notes=args.balanced_supervised_notes,
        analysis_min_duration=args.analysis_min_duration,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr_t5=args.lr_t5,
        lr_cnn=args.lr_cnn,
        patience=args.patience,
        wise_alpha=args.wise_alpha,
        playability_aux_weight=args.playability_aux_weight,
        seed=args.seed,
        resume=args.resume,
        pause_file=args.pause_file,
        mel_cache_path=args.mel_cache,
        synthetic_capo_prob=args.synthetic_capo_prob,
        force_gpu_lock=args.force_gpu_lock,
        use_muscriptor_latents=args.use_muscriptor_latents,
        muscriptor_latent_dir=args.muscriptor_latent_dir,
    )
    if summary.get("paused"):
        sys.exit(2)


if __name__ == "__main__":
    main()
