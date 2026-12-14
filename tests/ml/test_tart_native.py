"""Unit tests for native in-repo Stage-1 Kong CRNN and AudioFret T5 inference."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from src.ml.tart_audiofret import (
    DEFAULT_TOKENIZER_PATH,
    STANDARD_TUNING,
    AudioFeatureConfig,
    AudioFeatureExtractor,
    MidiTabTokenizerV3,
    V3ConstrainedProcessor,
    _build_chord_group_spans,
    _build_sliding_chunk_ranges,
)
from src.ml.tart_native import parse_tuning_high_to_low
from src.ml.tart_stage1 import (
    KongStage1CRNN,
    decode_stage1_regression_events,
    write_stage1_events_to_midi,
)
from src.training.trainers import stage1


def test_kong_stage1_crnn_forward_shapes_on_cpu() -> None:
    model = KongStage1CRNN()
    model.eval()
    waveform = torch.zeros(1, 16000, dtype=torch.float32)
    with torch.no_grad():
        out = model(waveform)
    for key in (
        "reg_onset_output",
        "reg_offset_output",
        "frame_output",
        "velocity_output",
    ):
        assert key in out
        assert tuple(out[key].shape) == (1, 101, 88)


def test_decode_stage1_regression_events_and_midi_roundtrip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    n_frames = 120
    reg_onset = np.zeros((n_frames, 88), dtype=np.float32)
    reg_offset = np.zeros((n_frames, 88), dtype=np.float32)
    frame_out = np.zeros((n_frames, 88), dtype=np.float32)
    vel_out = np.full((n_frames, 88), 0.75, dtype=np.float32)

    key_idx = 64 - 21
    reg_onset[20, key_idx] = 0.9
    reg_onset[19, key_idx] = 0.4
    reg_onset[21, key_idx] = 0.4
    frame_out[20:55, key_idx] = 0.85
    reg_offset[54, key_idx] = 0.8

    probabilities = {
        "reg_onset_output": reg_onset,
        "reg_offset_output": reg_offset,
        "frame_output": frame_out,
        "velocity_output": vel_out,
    }
    events = decode_stage1_regression_events(
        probabilities,
        onset_threshold=0.21,
        frame_threshold=0.14,
    )
    assert len(events) == 1
    assert events[0]["midi_note"] == 64
    assert 0.18 <= events[0]["onset_time"] <= 0.22

    monkeypatch.setattr(stage1, "TART_MIDI_UTILS", tmp_path / "missing-upstream")
    assert stage1._decode_val_events(probabilities, 0.21, 0.14, 0.30) == events

    midi_path = write_stage1_events_to_midi(events, tmp_path / "out.mid")
    assert midi_path.is_file() and midi_path.stat().st_size > 0


def test_audiofret_tokenizer_and_constrained_processor_enforce_exact_pitch() -> None:
    assert DEFAULT_TOKENIZER_PATH is None
    tok = MidiTabTokenizerV3.load(DEFAULT_TOKENIZER_PATH)
    tok.ensure_conditioning_tokens()
    prefix = tok.build_conditioning_prefix(0, STANDARD_TUNING)
    assert prefix[0] == "CAPO<0>"
    assert prefix[1].startswith("TUNING<64,")

    proc = V3ConstrainedProcessor(
        tok,
        target_pitches=[64],
        open_string_pitches=STANDARD_TUNING,
        chord_group_spans=[(0, 1)],
    )
    input_ids = torch.tensor([[tok.shared_token_to_id["<pad>"]]], dtype=torch.long)
    scores = torch.zeros((1, len(tok.shared_token_to_id)), dtype=torch.float32)
    masked = proc(input_ids, scores)
    valid_ids = (masked[0] > float("-inf")).nonzero(as_tuple=True)[0].tolist()
    assert valid_ids
    for tid in valid_ids:
        s_num, f_num = proc.tab_token_info[tid]
        assert STANDARD_TUNING[s_num - 1] + f_num == 64


def test_audio_feature_extractor_and_chunk_helpers() -> None:
    cfg = AudioFeatureConfig()
    ext = AudioFeatureExtractor(cfg)
    ext.eval()
    audio = np.zeros(cfg.sample_rate, dtype=np.float32)
    notes = [
        {"pitch": 64, "start": 0.1, "duration": 0.2},
        {"pitch": 67, "start": 0.105, "duration": 0.2},
        {"pitch": 69, "start": 0.5, "duration": 0.2},
    ]
    mels, pitches = ext.extract_batch_mels(audio, cfg.sample_rate, notes)
    assert tuple(mels.shape) == (3, 1, cfg.n_mels, ext.n_frames)
    assert tuple(pitches.shape) == (3,)
    with torch.no_grad():
        emb = ext(mels, pitches)
    assert tuple(emb.shape) == (3, cfg.embedding_dim)
    assert _build_chord_group_spans(notes) == [(0, 2), (0, 2), (2, 3)]
    assert _build_sliding_chunk_ranges(notes) == [(0, 3)]
    assert parse_tuning_high_to_low("40,45,50,55,59,64") == STANDARD_TUNING
