"""Native in-repo AudioFret (audio-conditioned FretT5) string/fret inference."""

from __future__ import annotations

from bisect import bisect_right
from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Sequence

import librosa
import numpy as np
import pretty_midi
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import (
    LogitsProcessor,
    LogitsProcessorList,
    T5Config,
    T5ForConditionalGeneration,
)

from src.utils.device import resolve_torch_device
from src.utils.safe_torch import safe_torch_load

STANDARD_TUNING: tuple[int, ...] = (64, 59, 55, 50, 45, 40)
HALF_STEP_DOWN_TUNING: tuple[int, ...] = tuple(p - 1 for p in STANDARD_TUNING)
FULL_STEP_DOWN_TUNING: tuple[int, ...] = tuple(p - 2 for p in STANDARD_TUNING)
DROP_D_TUNING: tuple[int, ...] = (64, 59, 55, 50, 45, 38)
DEFAULT_CONDITIONING_TUNINGS: tuple[tuple[int, ...], ...] = (
    STANDARD_TUNING,
    HALF_STEP_DOWN_TUNING,
    FULL_STEP_DOWN_TUNING,
    DROP_D_TUNING,
)

CONDITIONING_TOKENS = 2
DEFAULT_TOKENIZER_PATH: Path | None = None


@dataclass
class TabEvent:
    """Single timed tablature event emitted by AudioFret."""

    onset_sec: float
    duration_sec: float
    string: int
    fret: int
    pitch: int


@dataclass
class AudioFeatureConfig:
    """Configuration for per-note AudioFret mel-CNN feature extraction."""

    sample_rate: int = 22050
    n_mels: int = 64
    n_fft: int = 1024
    hop_length: int = 256
    segment_duration_sec: float = 0.2
    embedding_dim: int = 256
    cnn_channels: tuple[int, ...] = (32, 64, 128)
    cnn_kernel_size: int = 3
    dropout: float = 0.1
    use_spectral_cues: bool = False
    brightness_cutoff_hz: float = 1500.0
    use_muscriptor_latents: bool = False
    latent_dim: int = 1024
    latent_frame_rate: int = 100
    latent_context_pre_sec: float = 0.04
    latent_context_post_sec: float = 0.16


class AudioFeatureExtractor(nn.Module):
    """3-block 2D CNN + pitch-embedding fusion for per-note timbral cues."""

    def __init__(self, config: AudioFeatureConfig) -> None:
        super().__init__()
        self.config = config
        self.n_frames = 1 + int(
            config.sample_rate * config.segment_duration_sec / config.hop_length
        )
        channels = (3 if config.use_spectral_cues else 1, *config.cnn_channels)
        self.cnn = nn.Sequential()
        rows, columns = config.n_mels, self.n_frames
        for previous, current in zip(channels, channels[1:]):
            kernel = config.cnn_kernel_size
            self.cnn.append(nn.Conv2d(previous, current, kernel, padding=1))
            self.cnn.append(nn.BatchNorm2d(current))
            self.cnn.append(nn.ReLU())
            self.cnn.append(nn.MaxPool2d(kernel_size=2))
            rows = (rows + 3 - kernel) // 2
            columns = (columns + 3 - kernel) // 2

        self.cnn_output_size = channels[-1] * rows * columns
        width = config.embedding_dim

        def project(inputs: int, transform: nn.Module) -> nn.Sequential:
            return nn.Sequential(
                nn.Linear(inputs, width), transform, nn.Dropout(p=config.dropout)
            )

        self.projection = project(self.cnn_output_size, nn.LayerNorm(width))
        self.pitch_embedding = nn.Embedding(num_embeddings=128, embedding_dim=width)
        self.fusion = project(width * 2, nn.ReLU())
        if config.use_muscriptor_latents:
            self.muscriptor_latent_proj: nn.Linear | None = nn.Linear(
                int(config.latent_dim), int(config.embedding_dim)
            )
            self.latent_context_frames = int(
                round(
                    (config.latent_context_pre_sec + config.latent_context_post_sec)
                    * config.latent_frame_rate
                )
            )
        else:
            self.muscriptor_latent_proj = None
            self.latent_context_frames = 0

    def extract_mel_segment(
        self,
        audio: np.ndarray,
        sr: int,
        onset_sec: float,
        duration_sec: float | None = None,
    ) -> np.ndarray:
        seg_dur = min(
            float(duration_sec or self.config.segment_duration_sec),
            self.config.segment_duration_sec,
        )
        start_sample = max(0, int(onset_sec * sr))
        end_sample = min(len(audio), int((onset_sec + seg_dur) * sr))
        segment = audio[start_sample:end_sample]
        expected_samples = int(seg_dur * sr)
        if len(segment) < expected_samples:
            segment = np.pad(segment, (0, expected_samples - len(segment)))
        mel = librosa.feature.melspectrogram(
            y=segment.astype(np.float32),
            sr=sr,
            n_mels=self.config.n_mels,
            n_fft=self.config.n_fft,
            hop_length=self.config.hop_length,
        )
        mel_db = (librosa.power_to_db(mel, ref=np.max) + 80.0) / 80.0
        if mel_db.shape[1] < self.n_frames:
            mel_db = np.pad(mel_db, ((0, 0), (0, self.n_frames - mel_db.shape[1])))
        elif mel_db.shape[1] > self.n_frames:
            mel_db = mel_db[:, : self.n_frames]
        return mel_db.astype(np.float32)

    def _fit_cue_frames(self, values: np.ndarray) -> np.ndarray:
        if values.shape[-1] < self.n_frames:
            return np.pad(values, ((0, 0), (0, self.n_frames - values.shape[-1])))
        return values[..., : self.n_frames]

    def extract_spectral_segment(
        self,
        audio: np.ndarray,
        sr: int,
        onset_sec: float,
        duration_sec: float | None = None,
    ) -> np.ndarray:
        """Build the 3-channel spectral-cue patch for one note (T-R26-2).

        Channel 0 is the log-mel patch from :meth:`extract_mel_segment`.
        Channel 1 broadcasts the framewise Spectral Brightness
        ``B(t) = sum_{f > cutoff} |X(f,t)|^2 / (sum_f |X(f,t)|^2 + 1e-8)``
        across the 64 frequency rows, and channel 2 broadcasts the normalized
        positive Spectral Flux ``SF(t) = mean_f max(0, log1p|X(f,t)| -
        log1p|X(f,t-1)|)`` (Noise2Fret, arXiv:2608.30854 Table 3).

        Args:
            audio: Mono waveform samples.
            sr: Sample rate in Hz.
            onset_sec: Note onset time in seconds.
            duration_sec: Optional note duration; capped at the configured
                segment duration.

        Returns:
            A ``(3, n_mels, n_frames)`` float32 array.

        Raises:
            ValueError: If the config disables spectral cues.
        """
        if not self.config.use_spectral_cues:
            raise ValueError("Spectral cues require use_spectral_cues=True")
        mel = self.extract_mel_segment(audio, sr, onset_sec, duration_sec)
        seg_dur = min(
            float(duration_sec or self.config.segment_duration_sec),
            self.config.segment_duration_sec,
        )
        start_sample = max(0, int(onset_sec * sr))
        end_sample = min(len(audio), int((onset_sec + seg_dur) * sr))
        segment = audio[start_sample:end_sample]
        expected_samples = int(seg_dur * sr)
        if len(segment) < expected_samples:
            segment = np.pad(segment, (0, expected_samples - len(segment)))
        spec = librosa.stft(
            y=segment.astype(np.float32),
            n_fft=self.config.n_fft,
            hop_length=self.config.hop_length,
        )
        magnitude = np.abs(spec)
        freqs = librosa.fft_frequencies(sr=sr, n_fft=self.config.n_fft)
        high_mask = freqs > float(self.config.brightness_cutoff_hz)
        if not high_mask.any():
            high_mask = freqs >= float(self.config.brightness_cutoff_hz)
        power = magnitude**2
        brightness = power[high_mask].sum(axis=0) / (power.sum(axis=0) + 1e-8)
        log_magnitude = np.log1p(magnitude)
        increments = np.maximum(
            0.0, np.diff(log_magnitude, axis=1, prepend=log_magnitude[:, :1])
        )
        flux = increments.mean(axis=0)
        peak_flux = float(flux.max()) if flux.size else 0.0
        if peak_flux > 0.0:
            flux = flux / peak_flux
        brightness_rows = np.broadcast_to(
            brightness[None, :], (self.config.n_mels, brightness.size)
        )
        flux_rows = np.broadcast_to(flux[None, :], (self.config.n_mels, flux.size))
        patch = np.stack(
            [
                mel,
                self._fit_cue_frames(brightness_rows),
                self._fit_cue_frames(flux_rows),
            ]
        )
        return patch.astype(np.float32)

    def extract_batch_spectral_patches(
        self,
        audio: np.ndarray,
        sr: int,
        notes: list[dict[str, Any]],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Stack 3-channel spectral-cue patches and pitches for a note list.

        Args:
            audio: Mono waveform samples.
            sr: Sample rate in Hz.
            notes: Note mappings exposing ``start``/``onset``, optional
                ``duration``, and ``pitch``.

        Returns:
            Tuple of a ``(n_notes, 3, n_mels, n_frames)`` float32 tensor and a
            ``(n_notes,)`` long pitch tensor.

        Raises:
            ValueError: If the config disables spectral cues.
        """
        if not self.config.use_spectral_cues:
            raise ValueError("Spectral cues require use_spectral_cues=True")
        patches = []
        pitches = []
        for note in notes:
            onset = float(note.get("start", note.get("onset", 0.0)))
            duration = float(note.get("duration", self.config.segment_duration_sec))
            pitch = max(0, min(127, int(note["pitch"])))
            patches.append(self.extract_spectral_segment(audio, sr, onset, duration))
            pitches.append(pitch)
        patch_batch = torch.tensor(np.array(patches), dtype=torch.float32)
        pitch_batch = torch.tensor(pitches, dtype=torch.long)
        return patch_batch, pitch_batch

    def extract_batch_mels(
        self,
        audio: np.ndarray,
        sr: int,
        notes: list[dict[str, Any]],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        mels = []
        pitches = []
        for note in notes:
            onset = float(note.get("start", note.get("onset", 0.0)))
            duration = float(note.get("duration", self.config.segment_duration_sec))
            pitch = max(0, min(127, int(note["pitch"])))
            mels.append(self.extract_mel_segment(audio, sr, onset, duration))
            pitches.append(pitch)
        mel_batch = torch.tensor(np.array(mels), dtype=torch.float32).unsqueeze(1)
        pitch_batch = torch.tensor(pitches, dtype=torch.long)
        return mel_batch, pitch_batch

    def extract_batch_latents(
        self,
        latent_features: np.ndarray,
        notes: list[dict[str, Any]],
    ) -> torch.Tensor:
        """Slice per-note Layer-19 context windows ``[onset-0.04s, onset+0.16s]``.

        Args:
            latent_features: ``(T_100hz, latent_dim)`` frozen MuScriptor
                Layer-19 features on a 100 Hz timeline.
            notes: Note dicts carrying ``start`` (or ``onset``) in seconds.

        Returns:
            ``(N, latent_context_frames, latent_dim)`` float32 tensor; notes
            whose window falls outside the timeline receive zero rows.

        Raises:
            ValueError: If the extractor was built without latent fusion or
                the feature array has the wrong rank.
        """
        if self.muscriptor_latent_proj is None:
            raise ValueError(
                "Extractor built with use_muscriptor_latents=False cannot "
                "slice MuScriptor latents"
            )
        feats = np.asarray(latent_features)
        if feats.ndim != 2:
            raise ValueError(f"Expected (T, D) latents, got shape {feats.shape}")
        rate = int(self.config.latent_frame_rate)
        n_ctx = int(self.latent_context_frames)
        out = np.zeros((len(notes), n_ctx, int(feats.shape[1])), dtype=np.float32)
        for i, note in enumerate(notes):
            onset = float(note.get("start", note.get("onset", 0.0)))
            start = int(
                round((onset - float(self.config.latent_context_pre_sec)) * rate)
            )
            end = start + n_ctx
            src_start = max(0, start)
            src_end = min(int(feats.shape[0]), end)
            if src_end > src_start:
                dst_start = src_start - start
                out[i, dst_start : dst_start + (src_end - src_start), :] = feats[
                    src_start:src_end
                ]
        return torch.from_numpy(out)

    def forward(
        self,
        mel_batch: torch.Tensor,
        pitch_batch: torch.Tensor,
        latents: torch.Tensor | None = None,
    ) -> torch.Tensor:
        cnn_flat = self.cnn(mel_batch).view(mel_batch.size(0), -1)
        audio_emb = self.projection(cnn_flat)
        pitch_emb = self.pitch_embedding(pitch_batch)
        embedding = self.fusion(torch.cat([audio_emb, pitch_emb], dim=-1))
        if self.config.use_muscriptor_latents:
            if latents is None:
                raise ValueError(
                    "use_muscriptor_latents requires projected Layer-19 "
                    "context latents on every forward call"
                )
            if self.muscriptor_latent_proj is None:
                raise ValueError("Missing muscriptor_latent_proj module")
            projected = self.muscriptor_latent_proj(latents)
            embedding = embedding + projected.mean(dim=1)
        elif latents is not None:
            raise ValueError("latents supplied to a non-latent extractor")
        return embedding


class AudioConditionedFretT5(nn.Module):
    """T5 encoder-decoder conditioned on per-note mel-CNN audio embeddings."""

    def __init__(
        self,
        t5_model: T5ForConditionalGeneration,
        audio_config: AudioFeatureConfig,
    ) -> None:
        super().__init__()
        self.t5_model = t5_model
        self.audio_extractor = AudioFeatureExtractor(audio_config)

    def create_audio_augmented_inputs(
        self,
        input_ids: torch.Tensor,
        audio_embeddings: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        token_embeddings = self.t5_model.encoder.embed_tokens(input_ids)
        if audio_embeddings is None:
            return token_embeddings, attention_mask
        augmented = torch.cat(
            [
                token_embeddings[:, :CONDITIONING_TOKENS, :],
                audio_embeddings,
                token_embeddings[:, CONDITIONING_TOKENS:, :],
            ],
            dim=1,
        )
        if attention_mask is not None:
            audio_mask = torch.ones(
                token_embeddings.shape[0],
                audio_embeddings.shape[1],
                dtype=attention_mask.dtype,
                device=attention_mask.device,
            )
            augmented_mask: torch.Tensor | None = torch.cat(
                [
                    attention_mask[:, :CONDITIONING_TOKENS],
                    audio_mask,
                    attention_mask[:, CONDITIONING_TOKENS:],
                ],
                dim=1,
            )
        else:
            augmented_mask = None
        return augmented, augmented_mask

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        decoder_input_ids: torch.Tensor | None = None,
        audio_embeddings: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> Any:
        if audio_embeddings is not None and input_ids is not None:
            inputs_embeds, mask = self.create_audio_augmented_inputs(
                input_ids, audio_embeddings, attention_mask
            )
            return self.t5_model(
                inputs_embeds=inputs_embeds,
                attention_mask=mask,
                decoder_input_ids=decoder_input_ids,
                **kwargs,
            )
        return self.t5_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            decoder_input_ids=decoder_input_ids,
            **kwargs,
        )

    def generate(
        self,
        input_ids: torch.Tensor | None = None,
        audio_embeddings: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        t5_any: Any = self.t5_model
        if audio_embeddings is not None and input_ids is not None:
            inputs_embeds, mask = self.create_audio_augmented_inputs(
                input_ids, audio_embeddings, attention_mask
            )
            out: torch.Tensor = t5_any.generate(
                inputs_embeds=inputs_embeds,
                attention_mask=mask,
                **kwargs,
            )
            return out
        out_plain: torch.Tensor = t5_any.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            **kwargs,
        )
        return out_plain


class MidiTabTokenizerV3:
    """Minimal inference tokenizer matching the universal AudioFret v3 vocabulary."""

    SPECIAL_TOKENS: tuple[str, ...] = ("<pad>", "<eos>", "<unk>") + tuple(
        f"<extra_id_{i}>" for i in range(100)
    )

    def __init__(
        self,
        encoder_token_to_id: dict[str, int],
        decoder_token_to_id: dict[str, int],
    ) -> None:
        self.encoder_token_to_id = dict(encoder_token_to_id)
        self.decoder_token_to_id = dict(decoder_token_to_id)
        self._build_shared_vocabulary()

    @classmethod
    def load(
        cls, path: Path | str | None = DEFAULT_TOKENIZER_PATH
    ) -> MidiTabTokenizerV3:
        if path is None:
            from src.ml.audiofret_vocabulary import note_vocabularies

            return cls(*note_vocabularies(cls.SPECIAL_TOKENS))
        p = Path(path)
        if p.is_dir():
            p = p / "tokenizer.json"
        data = json.loads(p.read_text(encoding="utf-8"))
        return cls(
            encoder_token_to_id=dict(data["encoder_vocab"]["token_to_id"]),
            decoder_token_to_id=dict(data["decoder_vocab"]["token_to_id"]),
        )

    def _build_shared_vocabulary(self) -> None:
        shared_tokens: list[str] = []
        seen: dict[str, int] = {}
        for tok in self.SPECIAL_TOKENS:
            shared_tokens.append(tok)
            seen[tok] = len(seen)
        for vocab in (self.encoder_token_to_id, self.decoder_token_to_id):
            for tok in vocab:
                if tok not in seen:
                    seen[tok] = len(seen)
                    shared_tokens.append(tok)
        self.shared_token_to_id = {tok: idx for idx, tok in enumerate(shared_tokens)}
        self.shared_id_to_token = {
            idx: tok for tok, idx in self.shared_token_to_id.items()
        }
        unk_id = self.shared_token_to_id["<unk>"]
        self._encoder_to_shared = {
            tok: self.shared_token_to_id.get(tok, unk_id)
            for tok in self.encoder_token_to_id
        }

    def ensure_conditioning_tokens(
        self,
        capo_values: Sequence[int] = tuple(range(8)),
        tuning_options: Sequence[Sequence[int]] = DEFAULT_CONDITIONING_TUNINGS,
    ) -> None:
        added = False
        for capo in capo_values:
            tok = f"CAPO<{int(capo)}>"
            if tok not in self.encoder_token_to_id:
                self.encoder_token_to_id[tok] = len(self.encoder_token_to_id)
                added = True
        for tuning in tuning_options:
            vals = ",".join(str(int(p)) for p in tuning)
            tok = f"TUNING<{vals}>"
            if tok not in self.encoder_token_to_id:
                self.encoder_token_to_id[tok] = len(self.encoder_token_to_id)
                added = True
        if added:
            self._build_shared_vocabulary()

    def build_conditioning_prefix(self, capo: int, tuning: Sequence[int]) -> list[str]:
        vals = ",".join(str(int(p)) for p in tuning)
        return [f"CAPO<{int(capo)}>", f"TUNING<{vals}>"]

    def encode_encoder_tokens_shared(self, tokens: Sequence[str]) -> list[int]:
        unk_id = self.shared_token_to_id["<unk>"]
        return [self._encoder_to_shared.get(tok, unk_id) for tok in tokens]

    def shared_to_decoder_tokens(self, ids: Sequence[int]) -> list[str]:
        dec_vocab = self.decoder_token_to_id
        return [
            tok
            if (tok := self.shared_id_to_token.get(int(idx))) in dec_vocab
            else "<unk>"
            for idx in ids
        ]

    def get_tab_token_ids(self) -> list[int]:
        return [
            self.shared_token_to_id[tok]
            for tok in self.decoder_token_to_id
            if tok.startswith("TAB<")
        ]

    def get_time_shift_token_ids(self) -> list[int]:
        return [
            self.shared_token_to_id[tok]
            for tok in self.decoder_token_to_id
            if tok.startswith("TIME_SHIFT<")
        ]


class V3ConstrainedProcessor(LogitsProcessor):
    """Exact-pitch, chord-aware TAB <-> TIME_SHIFT constrained LogitsProcessor."""

    def __init__(
        self,
        tokenizer: MidiTabTokenizerV3,
        *,
        max_chord_size: int = 6,
        max_fret_span: int = 5,
        target_pitches: list[int] | None = None,
        open_string_pitches: tuple[int, ...] = STANDARD_TUNING,
        chord_group_spans: list[tuple[int, int]] | None = None,
    ) -> None:
        self.tokenizer = tokenizer
        self.max_chord_size = max_chord_size
        self.max_fret_span = max_fret_span
        self.target_pitches = (
            [int(p) for p in target_pitches] if target_pitches is not None else None
        )
        self.open_string_pitches = tuple(int(p) for p in open_string_pitches)

        self.tab_ids: set[int] = set(tokenizer.get_tab_token_ids())
        self.time_shift_ids: set[int] = set(tokenizer.get_time_shift_token_ids())
        self.eos_id: int = tokenizer.shared_token_to_id["<eos>"]
        self.pad_id: int = tokenizer.shared_token_to_id["<pad>"]
        self.zero_time_shift_id: int = tokenizer.shared_token_to_id.get(
            "TIME_SHIFT<0>", -1
        )

        self.tab_token_info: dict[int, tuple[int, int]] = {}
        self.tab_token_pitch: dict[int, int] = {}
        self.pitch_to_tab_ids: dict[int, list[int]] = {}
        for tok, tid in tokenizer.shared_token_to_id.items():
            if tok.startswith("TAB<") and tok.endswith(">"):
                parts = tok[4:-1].split(",")
                if len(parts) == 2:
                    s_num, f_num = int(parts[0]), int(parts[1])
                    self.tab_token_info[tid] = (s_num, f_num)
                    if 1 <= s_num <= len(self.open_string_pitches):
                        sounding = int(self.open_string_pitches[s_num - 1]) + f_num
                        self.tab_token_pitch[tid] = sounding
                        self.pitch_to_tab_ids.setdefault(sounding, []).append(tid)

        self.group_span_by_note: dict[int, tuple[int, int]] = {}
        self.group_pitches_by_span: dict[tuple[int, int], tuple[int, ...]] = {}
        if self.target_pitches is not None:
            n = len(self.target_pitches)
            spans = (
                chord_group_spans
                if (chord_group_spans and len(chord_group_spans) == n)
                else [(i, i + 1) for i in range(n)]
            )
            for idx, (s0, s1) in enumerate(spans):
                self.group_span_by_note[idx] = (s0, s1)
                if (s0, s1) not in self.group_pitches_by_span:
                    self.group_pitches_by_span[(s0, s1)] = tuple(
                        self.target_pitches[s0:s1]
                    )

    def _can_complete_pitches(
        self,
        remaining: list[int],
        used_strings: set[int],
        min_f: int | None,
        max_f: int | None,
        span_limit: int | None,
    ) -> bool:
        if not remaining:
            return True
        if len(remaining) > len(self.open_string_pitches) - len(used_strings):
            return False
        best_idx = -1
        best_choices: list[tuple[int, int]] | None = None
        for idx, p in enumerate(remaining):
            choices: list[tuple[int, int]] = []
            for tid in self.pitch_to_tab_ids.get(p, ()):
                s, f = self.tab_token_info[tid]
                if s in used_strings:
                    continue
                if (
                    span_limit is not None
                    and f > 0
                    and min_f is not None
                    and max_f is not None
                ):
                    if (max(max_f, f) - min(min_f, f)) > span_limit:
                        continue
                choices.append((s, f))
            if not choices:
                return False
            if best_choices is None or len(choices) < len(best_choices):
                best_choices = choices
                best_idx = idx
                if len(best_choices) == 1:
                    break
        rest = remaining[:best_idx] + remaining[best_idx + 1 :]
        for s, f in best_choices or ():
            used_strings.add(s)
            n_min = (
                f
                if (f > 0 and min_f is None)
                else (min(min_f, f) if (f > 0 and min_f is not None) else min_f)
            )
            n_max = (
                f
                if (f > 0 and max_f is None)
                else (max(max_f, f) if (f > 0 and max_f is not None) else max_f)
            )
            ok = self._can_complete_pitches(
                rest, used_strings, n_min, n_max, span_limit
            )
            used_strings.remove(s)
            if ok:
                return True
        return False

    def _nearest_playable_tabs(
        self,
        target_pitches: Sequence[int],
        used_strings: set[int],
        min_f: int | None,
        max_f: int | None,
    ) -> list[int]:
        all_playable = [
            tid
            for tid in self.tab_ids
            if tid in self.tab_token_info and tid in self.tab_token_pitch
        ]
        if not all_playable:
            return list(self.tab_ids)

        def _filter(unused: bool, span: bool) -> list[int]:
            pool: list[int] = []
            for tid in all_playable:
                s, f = self.tab_token_info[tid]
                if unused and s in used_strings:
                    continue
                if span and f > 0 and min_f is not None and max_f is not None:
                    if (max(max_f, f) - min(min_f, f)) > self.max_fret_span:
                        continue
                pool.append(tid)
            return pool

        pool = _filter(True, True) or _filter(True, False) or _filter(False, False)
        best_dist = min(
            min(abs(self.tab_token_pitch[tid] - int(tp)) for tp in target_pitches)
            for tid in pool
        )
        return [
            tid
            for tid in pool
            if min(abs(self.tab_token_pitch[tid] - int(tp)) for tp in target_pitches)
            == best_dist
        ]

    def _filter_tabs_by_target_pitch(
        self, candidate_tabs: list[int], chord_state: dict[str, Any]
    ) -> list[int]:
        if not self.target_pitches:
            return candidate_tabs
        note_idx = int(chord_state.get("total_tabs_emitted", 0))
        if note_idx >= len(self.target_pitches):
            return candidate_tabs

        used_strings: set[int] = set(chord_state.get("strings_used", set()))
        frets: list[int] = list(chord_state.get("frets_used", []))
        min_f = min(frets) if frets else None
        max_f = max(frets) if frets else None

        span = self.group_span_by_note.get(note_idx, (note_idx, note_idx + 1))
        group_pitches = list(
            self.group_pitches_by_span.get(span, (int(self.target_pitches[note_idx]),))
        )
        used_counts: Counter[int] = Counter(chord_state.get("pitches_used_counts", {}))
        rem_counter = Counter(group_pitches)
        for p_used, cnt in used_counts.items():
            if rem_counter[p_used] > 0:
                rem_counter[p_used] = max(0, rem_counter[p_used] - cnt)
        remaining = list(rem_counter.elements()) or [int(self.target_pitches[note_idx])]
        playable = [p for p in remaining if self.pitch_to_tab_ids.get(p)]
        if not playable:
            return self._nearest_playable_tabs(remaining, used_strings, min_f, max_f)

        target_set = set(playable)
        cand_set = set(candidate_tabs)

        tier1: list[int] = []
        for tid in candidate_tabs:
            p = self.tab_token_pitch.get(tid)
            if p not in target_set or tid not in self.tab_token_info:
                continue
            s, f = self.tab_token_info[tid]
            if s in used_strings:
                continue
            rem = list(playable)
            rem.remove(p)
            next_used = set(used_strings) | {s}
            n_min = (
                f
                if (f > 0 and min_f is None)
                else (min(min_f, f) if (f > 0 and min_f is not None) else min_f)
            )
            n_max = (
                f
                if (f > 0 and max_f is None)
                else (max(max_f, f) if (f > 0 and max_f is not None) else max_f)
            )
            if self._can_complete_pitches(
                rem, next_used, n_min, n_max, self.max_fret_span
            ):
                tier1.append(tid)
        if tier1:
            return tier1

        all_exact_unused = [
            tid
            for p in sorted(target_set)
            for tid in self.pitch_to_tab_ids.get(p, ())
            if self.tab_token_info[tid][0] not in used_strings
        ]
        tier2 = [
            tid
            for tid in all_exact_unused
            if self._can_complete_pitches(
                [
                    x
                    for i, x in enumerate(playable)
                    if i != playable.index(self.tab_token_pitch[tid])
                ],
                set(used_strings) | {self.tab_token_info[tid][0]},
                None,
                None,
                None,
            )
        ]
        if tier2:
            tier2_in_span = [tid for tid in tier2 if tid in cand_set]
            return tier2_in_span or tier2

        in_span = [tid for tid in all_exact_unused if tid in cand_set]
        if in_span:
            return in_span
        if all_exact_unused:
            return all_exact_unused
        all_any = [
            tid for p in sorted(target_set) for tid in self.pitch_to_tab_ids.get(p, ())
        ]
        return all_any or candidate_tabs

    def _track_chord_state(self, input_ids: torch.Tensor) -> list[dict[str, Any]]:
        states: list[dict[str, Any]] = []
        for b in range(input_ids.shape[0]):
            seq = input_ids[b].tolist()
            total_tabs = sum(1 for tok in seq if int(tok) in self.tab_token_info)
            strings_used: set[int] = set()
            frets_used: list[int] = []
            pitches_counts: Counter[int] = Counter()
            for tok in reversed(seq):
                tid = int(tok)
                if tid == self.pad_id:
                    continue
                if tid in self.time_shift_ids and tid != self.zero_time_shift_id:
                    break
                if tid in self.tab_token_info:
                    s_num, f_num = self.tab_token_info[tid]
                    strings_used.add(s_num)
                    if tid in self.tab_token_pitch:
                        pitches_counts[self.tab_token_pitch[tid]] += 1
                    if f_num > 0:
                        frets_used.append(f_num)
            states.append(
                {
                    "strings_used": strings_used,
                    "frets_used": frets_used,
                    "pitches_used_counts": pitches_counts,
                    "total_tabs_emitted": total_tabs,
                }
            )
        return states

    def _get_allowed_tokens(
        self, last_token_id: int, chord_state: dict[str, Any]
    ) -> list[int]:
        total_emitted = int(chord_state.get("total_tabs_emitted", 0))
        if last_token_id in self.tab_ids:
            allowed = list(self.time_shift_ids)
            if self.target_pitches is not None and 0 < total_emitted <= len(
                self.target_pitches
            ):
                prev_idx = total_emitted - 1
                _, g_stop = self.group_span_by_note.get(
                    prev_idx, (prev_idx, prev_idx + 1)
                )
                if prev_idx + 1 < g_stop and self.zero_time_shift_id != -1:
                    return [self.zero_time_shift_id]
                if self.zero_time_shift_id in allowed:
                    allowed.remove(self.zero_time_shift_id)
                return allowed
            if (
                len(chord_state["strings_used"]) >= self.max_chord_size
                and self.zero_time_shift_id in allowed
            ):
                allowed.remove(self.zero_time_shift_id)
            return allowed

        if last_token_id == self.zero_time_shift_id:
            frets = chord_state.get("frets_used", [])
            min_f = min(frets) if frets else None
            max_f = max(frets) if frets else None
            allowed_tabs: list[int] = []
            for tid in self.tab_ids:
                info = self.tab_token_info.get(tid)
                if info is None:
                    continue
                s_num, f_num = info
                if s_num in chord_state["strings_used"]:
                    continue
                if f_num > 0 and min_f is not None and max_f is not None:
                    if (max(max_f, f_num) - min(min_f, f_num)) > self.max_fret_span:
                        continue
                allowed_tabs.append(tid)
            return self._filter_tabs_by_target_pitch(allowed_tabs, chord_state)

        if last_token_id in self.time_shift_ids:
            if self.target_pitches is not None:
                if total_emitted >= len(self.target_pitches):
                    return [self.eos_id]
                return self._filter_tabs_by_target_pitch(
                    list(self.tab_ids), chord_state
                )
            return list(self.tab_ids) + [self.eos_id]

        return self._filter_tabs_by_target_pitch(list(self.tab_ids), chord_state)

    def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        chord_states = self._track_chord_state(input_ids)
        constrained = torch.full_like(scores, float("-inf"))
        for b in range(input_ids.shape[0]):
            non_pad = input_ids[b] != self.pad_id
            last_pos = int(non_pad.nonzero()[-1].item()) if non_pad.any() else -1
            last_tok = (
                int(input_ids[b, last_pos].item()) if last_pos >= 0 else self.pad_id
            )
            allowed = self._get_allowed_tokens(last_tok, chord_states[b])
            constrained[b, allowed] = scores[b, allowed]
        return constrained


class ExplicitNoteEventConstrainedProcessor(LogitsProcessor):
    """Explicit ``NOTE_ON_PITCH -> TAB -> NOTE_OFF_PITCH`` state machine.

    Opt-in decoder mode for small-corpus real-guitar fine-tuning experiments
    (T-R26-2, arXiv:2607.26440). The processor masks every logit outside the
    currently legal event: only ``NOTE_ON_PITCH<p>`` tokens (plus optional
    end-of-sequence) may start a note, a ``TAB<s,f>`` token must sound exactly
    the pitch announced by the pending ``NOTE_ON_PITCH``, and a
    ``NOTE_OFF_PITCH<p>`` must follow its own ``TAB`` before or between the
    next note events. The default v10 tokenizer vocabulary has no
    ``NOTE_ON_PITCH``/``NOTE_OFF_PITCH`` tokens, so this mode requires an
    extended-vocabulary experiment and never alters the default path.

    String numbers follow the repo convention: ``1`` is the highest-pitched
    string and ``open_string_pitches`` is ordered high-to-low.
    """

    def __init__(
        self,
        tokenizer: MidiTabTokenizerV3,
        *,
        open_string_pitches: tuple[int, ...] = STANDARD_TUNING,
        allow_eos: bool = True,
    ) -> None:
        self.open_string_pitches = tuple(int(p) for p in open_string_pitches)
        self.allow_eos = bool(allow_eos)
        self.eos_id: int = tokenizer.shared_token_to_id["<eos>"]

        self.tab_token_info: dict[int, tuple[int, int]] = {}
        self.tab_token_pitch: dict[int, int] = {}
        self.pitch_to_tab_ids: dict[int, list[int]] = {}
        self.note_on_ids: dict[int, int] = {}
        self.note_off_ids: dict[int, int] = {}
        for tok, tid in tokenizer.shared_token_to_id.items():
            if tok.startswith("TAB<") and tok.endswith(">"):
                parts = tok[4:-1].split(",")
                if len(parts) == 2:
                    s_num, f_num = int(parts[0]), int(parts[1])
                    self.tab_token_info[tid] = (s_num, f_num)
                    if 1 <= s_num <= len(self.open_string_pitches):
                        sounding = int(self.open_string_pitches[s_num - 1]) + f_num
                        self.tab_token_pitch[tid] = sounding
                        self.pitch_to_tab_ids.setdefault(sounding, []).append(tid)
            elif tok.startswith("NOTE_ON_PITCH<") and tok.endswith(">"):
                self.note_on_ids[int(tok[14:-1])] = tid
            elif tok.startswith("NOTE_OFF_PITCH<") and tok.endswith(">"):
                self.note_off_ids[int(tok[15:-1])] = tid
        if not self.note_on_ids:
            raise ValueError(
                "Vocabulary lacks NOTE_ON_PITCH<p> tokens; explicit note-event "
                "decoding requires an extended-vocabulary experiment"
            )
        if not self.note_off_ids:
            raise ValueError(
                "Vocabulary lacks NOTE_OFF_PITCH<p> tokens; explicit note-event "
                "decoding requires an extended-vocabulary experiment"
            )
        if not self.tab_token_pitch:
            raise ValueError("Vocabulary lacks pitch-mappable TAB<s,f> tokens")
        self.all_note_on_ids = sorted(
            tid
            for pitch, tid in self.note_on_ids.items()
            if pitch in self.pitch_to_tab_ids
        )
        self.on_id_to_pitch = {tid: pitch for pitch, tid in self.note_on_ids.items()}
        self.off_id_to_pitch = {tid: pitch for pitch, tid in self.note_off_ids.items()}
        self.tab_id_set = frozenset(self.tab_token_pitch)
        self.off_id_by_pitch = {
            pitch: self.note_off_ids[pitch]
            for pitch in self.note_off_ids
            if pitch in self.note_on_ids
        }

    def _scan_state(self, row: torch.Tensor) -> tuple[int | None, Counter[int]]:
        awaiting_tab: int | None = None
        awaiting_off: Counter[int] = Counter()
        for token in row.tolist():
            token = int(token)
            if token in self.on_id_to_pitch:
                awaiting_tab = self.on_id_to_pitch[token]
            elif token in self.tab_id_set:
                if awaiting_tab is not None:
                    awaiting_tab = None
                awaiting_off[self.tab_token_pitch[token]] += 1
            elif token in self.off_id_to_pitch:
                pitch = self.off_id_to_pitch[token]
                if awaiting_off[pitch] <= 1:
                    awaiting_off.pop(pitch, None)
                else:
                    awaiting_off[pitch] -= 1
        return awaiting_tab, awaiting_off

    def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        constrained = torch.full_like(scores, float("-inf"))
        for b in range(input_ids.shape[0]):
            awaiting_tab, awaiting_off = self._scan_state(input_ids[b])
            allowed: list[int] = []
            if awaiting_tab is not None:
                allowed = list(self.pitch_to_tab_ids.get(awaiting_tab, []))
            elif awaiting_off:
                allowed = [
                    self.off_id_by_pitch[p]
                    for p in sorted(awaiting_off)
                    if p in self.off_id_by_pitch
                ]
                allowed.extend(self.all_note_on_ids)
            else:
                allowed = list(self.all_note_on_ids)
                if self.allow_eos:
                    allowed.append(self.eos_id)
            allowed = [tid for tid in allowed if 0 <= tid < scores.shape[1]]
            if not allowed and 0 <= self.eos_id < scores.shape[1]:
                allowed = [self.eos_id]
            constrained[b, allowed] = scores[b, allowed]
        return constrained


_AUDIOFRET_CACHE: dict[
    tuple[str, str], tuple[AudioConditionedFretT5, AudioFeatureConfig]
] = {}


def clear_audiofret_cache() -> None:
    """Release cached native AudioFret models from memory."""
    _AUDIOFRET_CACHE.clear()


def load_native_audiofret(
    checkpoint_path: Path,
    tokenizer: MidiTabTokenizerV3,
    device: str | None = None,
) -> tuple[AudioConditionedFretT5, AudioFeatureConfig]:
    """Load an AudioFret checkpoint natively using HuggingFace T5 + AudioFeatureExtractor."""
    resolved_dev = device or resolve_torch_device()
    key = (str(checkpoint_path.resolve()), resolved_dev)
    if key in _AUDIOFRET_CACHE:
        return _AUDIOFRET_CACHE[key]

    ck = safe_torch_load(checkpoint_path, map_location="cpu")
    t5_sd = ck["model_state_dict"]
    vocab_size = (
        int(t5_sd["shared.weight"].shape[0])
        if "shared.weight" in t5_sd
        else int(t5_sd["encoder.embed_tokens.weight"].shape[0])
    )
    ffn_type = "gated-gelu" if any("wi_0" in k for k in t5_sd) else "relu"

    hf_config = T5Config(
        vocab_size=vocab_size,
        d_model=256,
        d_ff=1024,
        num_layers=6,
        num_heads=8,
        dropout_rate=0.1,
        feed_forward_proj=ffn_type,
        is_encoder_decoder=True,
        eos_token_id=tokenizer.shared_token_to_id["<eos>"],
        pad_token_id=tokenizer.shared_token_to_id["<pad>"],
    )
    hf_config.decoder_start_token_id = tokenizer.shared_token_to_id.get("<sos>", 0)
    t5 = T5ForConditionalGeneration(hf_config)
    t5.load_state_dict(t5_sd, strict=False)

    ae_sd = ck.get("audio_extractor_state_dict")
    first_conv = ae_sd.get("cnn.0.weight") if isinstance(ae_sd, dict) else None
    use_spectral_cues = (
        isinstance(first_conv, torch.Tensor)
        and first_conv.ndim == 4
        and int(first_conv.shape[1]) == 3
    )
    proj_w = (
        ae_sd.get("muscriptor_latent_proj.weight") if isinstance(ae_sd, dict) else None
    )
    if isinstance(proj_w, torch.Tensor) and proj_w.ndim == 2:
        use_latents = True
        latent_dim = int(proj_w.shape[1])
    else:
        use_latents = False
        latent_dim = 1024
    audio_config = AudioFeatureConfig(
        embedding_dim=256,
        use_spectral_cues=use_spectral_cues,
        use_muscriptor_latents=use_latents,
        latent_dim=latent_dim,
    )
    model = AudioConditionedFretT5(t5, audio_config)
    if ae_sd is not None:
        model.audio_extractor.load_state_dict(ae_sd)
    model.to(resolved_dev).eval()
    _AUDIOFRET_CACHE[key] = (model, audio_config)
    return model, audio_config


def _load_midi_notes(midi_path: Path) -> list[dict[str, Any]]:
    pm = pretty_midi.PrettyMIDI(str(midi_path))
    notes: list[dict[str, Any]] = []
    for inst in pm.instruments:
        if inst.is_drum:
            continue
        for n in inst.notes:
            notes.append(
                {
                    "pitch": int(n.pitch),
                    "start": float(n.start),
                    "duration": float(n.end - n.start),
                }
            )
    notes.sort(key=lambda x: (round(float(x["start"]), 4), int(x["pitch"])))
    return notes


def _build_chord_group_spans(chunk: list[dict[str, Any]]) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = [(k, k + 1) for k in range(len(chunk))]
    i = 0
    while i < len(chunk):
        j = i + 1
        while (
            j < len(chunk)
            and abs(float(chunk[j]["start"]) - float(chunk[i]["start"])) < 0.02
        ):
            j += 1
        for k in range(i, j):
            spans[k] = (i, j)
        i = j
    return spans


def _build_sliding_chunk_ranges(
    midi_notes: list[dict[str, Any]],
    max_notes_per_chunk: int = 100,
    stride: int = 50,
    rest_split_sec: float = 2.0,
    min_phrase_notes: int = 8,
) -> list[tuple[int, int]]:
    n_total = len(midi_notes)
    if n_total == 0:
        return []
    phrases: list[tuple[int, int]] = []
    p_start = 0
    for idx in range(1, n_total):
        prev_end = float(midi_notes[idx - 1]["start"]) + float(
            midi_notes[idx - 1]["duration"]
        )
        if (float(midi_notes[idx]["start"]) - prev_end) >= rest_split_sec and (
            idx - p_start
        ) >= min_phrase_notes:
            phrases.append((p_start, idx))
            p_start = idx
    phrases.append((p_start, n_total))

    stride = max(1, min(stride, max_notes_per_chunk))
    ranges: list[tuple[int, int]] = []
    for ph_start, ph_end in phrases:
        if (ph_end - ph_start) <= max_notes_per_chunk:
            ranges.append((ph_start, ph_end))
            continue
        start = ph_start
        while start < ph_end:
            while (
                start > ph_start
                and abs(
                    float(midi_notes[start]["start"])
                    - float(midi_notes[start - 1]["start"])
                )
                < 0.02
            ):
                start -= 1
            end = min(ph_end, start + max_notes_per_chunk)
            while (
                end < ph_end
                and abs(
                    float(midi_notes[end]["start"])
                    - float(midi_notes[end - 1]["start"])
                )
                < 0.02
            ):
                end += 1
            if not ranges or ranges[-1] != (start, end):
                ranges.append((start, end))
            if end >= ph_end:
                break
            start += stride
    return ranges


def _align_chunk_predictions(
    chunk: list[dict[str, Any]],
    tab_preds: list[tuple[int, int]],
    effective_open: tuple[int, ...],
) -> list[tuple[int, int]]:
    padded = [tab_preds[i] if i < len(tab_preds) else (1, 0) for i in range(len(chunk))]
    aligned: list[tuple[int, int]] = []
    i = 0
    while i < len(chunk):
        j = i + 1
        while (
            j < len(chunk)
            and abs(float(chunk[j]["start"]) - float(chunk[i]["start"])) < 0.02
        ):
            j += 1
        cluster_notes = chunk[i:j]
        cluster_preds = list(padded[i:j])
        used_indices: set[int] = set()
        used_strings: set[int] = set()
        for note in cluster_notes:
            target_p = int(note["pitch"])
            matched: tuple[int, int] | None = None
            for idx_p, (s, f) in enumerate(cluster_preds):
                if idx_p in used_indices:
                    continue
                if (
                    1 <= s <= len(effective_open)
                    and effective_open[s - 1] + f == target_p
                    and s not in used_strings
                ):
                    matched = (s, f)
                    used_indices.add(idx_p)
                    break
            if matched is None:
                for s_idx, open_p in enumerate(effective_open):
                    s_num = s_idx + 1
                    f_num = target_p - open_p
                    if 0 <= f_num <= 24 and s_num not in used_strings:
                        matched = (s_num, f_num)
                        break
            if matched is None:
                matched = cluster_preds[0]
            used_strings.add(matched[0])
            aligned.append(matched)
        i = j
    return aligned


def _normalize_analysis_durations(
    midi_notes: list[dict[str, Any]], analysis_min_dur_sec: float
) -> list[dict[str, Any]]:
    if analysis_min_dur_sec <= 0.0 or not midi_notes:
        return [dict(n) for n in midi_notes]
    attacks: dict[int, list[float]] = {}
    for note in midi_notes:
        attacks.setdefault(int(note["pitch"]), []).append(float(note["start"]))
    attacks = {p: sorted(set(ts)) for p, ts in attacks.items()}
    out_notes: list[dict[str, Any]] = []
    for note in midi_notes:
        onset = float(note["start"])
        raw_dur = float(note["duration"])
        pitch = int(note["pitch"])
        proposed = max(raw_dur, float(analysis_min_dur_sec))
        later = bisect_right(attacks[pitch], onset)
        if later < len(attacks[pitch]):
            proposed = min(proposed, attacks[pitch][later] - onset)
        item = dict(note)
        item["duration"] = round(max(raw_dur, proposed), 6) if proposed > 0 else raw_dur
        out_notes.append(item)
    return out_notes


def _extract_chunk_tab_priors(
    model: AudioConditionedFretT5,
    tokenizer: MidiTabTokenizerV3,
    inp: torch.Tensor,
    audio_emb: torch.Tensor,
    seq_ids: torch.Tensor,
    chunk: list[dict[str, Any]],
    effective_open: tuple[int, ...],
) -> list[dict[str, float]]:
    if seq_ids.shape[1] < 2:
        return [{} for _ in chunk]
    try:
        with torch.no_grad():
            fwd = model(
                input_ids=inp,
                audio_embeddings=audio_emb,
                decoder_input_ids=seq_ids[:, :-1],
            )
            logits = fwd.logits[0]
    except Exception:
        return [{} for _ in chunk]

    tab_lookup: dict[tuple[int, int], int] = {}
    for tok_str, tok_id in tokenizer.shared_token_to_id.items():
        if tok_str.startswith("TAB<") and tok_str.endswith(">"):
            parts = tok_str[4:-1].split(",")
            if len(parts) == 2:
                tab_lookup[(int(parts[0]), int(parts[1]))] = int(tok_id)

    emitted_toks = tokenizer.shared_to_decoder_tokens(seq_ids[0, 1:].cpu().tolist())
    tab_steps = [i for i, tok in enumerate(emitted_toks) if tok.startswith("TAB<")]

    priors: list[dict[str, float]] = []
    for note_i, note in enumerate(chunk):
        if note_i >= len(tab_steps) or tab_steps[note_i] >= logits.shape[0]:
            priors.append({})
            continue
        step_i = tab_steps[note_i]
        pitch = int(note["pitch"])
        cand_ids: list[int] = []
        cand_keys: list[str] = []
        for s_1idx, open_p in enumerate(effective_open, start=1):
            fret = pitch - int(open_p)
            if 0 <= fret <= 24 and (s_1idx, fret) in tab_lookup:
                cand_ids.append(tab_lookup[(s_1idx, fret)])
                cand_keys.append(f"{6 - s_1idx},{fret}")
        if not cand_ids:
            priors.append({})
            continue
        probs = F.softmax(logits[step_i, cand_ids].float(), dim=-1).cpu().tolist()
        priors.append({k: round(float(p), 4) for k, p in zip(cand_keys, probs)})
    return priors


def run_audiofret_native(
    midi_path: Path,
    audio_path: Path,
    checkpoint_path: Path,
    *,
    tuning: tuple[int, ...] = STANDARD_TUNING,
    capo: int = 0,
    priors_out_path: Path | None = None,
    max_notes_per_chunk: int = 100,
    analysis_min_dur_sec: float = 0.0,
    tokenizer_path: Path | None = DEFAULT_TOKENIZER_PATH,
    device: str | None = None,
) -> list[TabEvent]:
    """Run native in-repo AudioFret inference on Stage-1 MIDI + guitar audio."""
    resolved_dev = device or resolve_torch_device()
    tokenizer = MidiTabTokenizerV3.load(tokenizer_path)
    tokenizer.ensure_conditioning_tokens(
        capo_values=tuple(range(8)),
        tuning_options=DEFAULT_CONDITIONING_TUNINGS,
    )
    model, audio_config = load_native_audiofret(
        checkpoint_path, tokenizer, device=resolved_dev
    )

    midi_notes = _load_midi_notes(midi_path)
    if not midi_notes:
        if priors_out_path is not None:
            priors_out_path.write_text("[]", encoding="utf-8")
        return []

    extractor = model.audio_extractor
    audio, sr = librosa.load(str(audio_path), sr=audio_config.sample_rate)
    analysis_notes = (
        _normalize_analysis_durations(midi_notes, analysis_min_dur_sec)
        if analysis_min_dur_sec > 0.0
        else midi_notes
    )

    effective_open = tuple(int(p) + int(capo) for p in tuning)
    cond_tuning = tuple(int(x) for x in tuning)
    if cond_tuning not in DEFAULT_CONDITIONING_TUNINGS:
        if len(cond_tuning) == 6 and (cond_tuning[4] - cond_tuning[5]) >= 7:
            cond_tuning = DROP_D_TUNING
        else:
            cond_tuning = min(
                DEFAULT_CONDITIONING_TUNINGS[:3],
                key=lambda cand: sum(abs(a - b) for a, b in zip(cand, cond_tuning)),
            )
    cond_capo = max(0, min(7, int(capo)))
    cond_open = tuple(int(p) + cond_capo for p in cond_tuning)
    diffs = [c_p - e_p for c_p, e_p in zip(cond_open, effective_open)]
    pitch_shift = diffs[0] if (len(diffs) == 6 and len(set(diffs)) == 1) else 0
    proc_open = cond_open if pitch_shift != 0 else effective_open

    stride = max(1, max_notes_per_chunk // 2)
    chunk_ranges = _build_sliding_chunk_ranges(
        midi_notes, max_notes_per_chunk=max_notes_per_chunk, stride=stride
    )

    best_preds: list[tuple[int, int]] = [(1, 0)] * len(midi_notes)
    best_priors: list[dict[str, float]] = [{} for _ in range(len(midi_notes))]
    pooled_priors: list[dict[str, float]] = [{} for _ in range(len(midi_notes))]
    pooled_weights: list[float] = [0.0] * len(midi_notes)
    best_margins: list[float] = [-1.0] * len(midi_notes)

    for chunk_start, chunk_end in chunk_ranges:
        raw_chunk = analysis_notes[chunk_start:chunk_end]
        if not raw_chunk:
            continue
        chunk = [
            dict(n, pitch=max(0, min(127, int(n["pitch"]) + pitch_shift)))
            for n in raw_chunk
        ]
        target_pitches = [int(n["pitch"]) for n in chunk]
        chord_spans = _build_chord_group_spans(chunk)
        processor = V3ConstrainedProcessor(
            tokenizer,
            target_pitches=target_pitches,
            open_string_pitches=proc_open,
            chord_group_spans=chord_spans,
        )

        enc_tokens: list[str] = []
        for i, note in enumerate(chunk):
            dur = max(
                100,
                min(5000, int(round(float(note["duration"]) * 1000.0 / 100.0)) * 100),
            )
            is_chord = (
                i < len(chunk) - 1
                and abs(float(chunk[i + 1]["start"]) - float(note["start"])) < 0.02
            )
            token_dur = 0 if is_chord else dur
            enc_tokens.extend(
                [
                    f"NOTE_ON<{note['pitch']}>",
                    f"TIME_SHIFT<{token_dur}>",
                    f"NOTE_OFF<{note['pitch']}>",
                ]
            )
        prefix = tokenizer.build_conditioning_prefix(cond_capo, cond_tuning)
        enc_ids = tokenizer.encode_encoder_tokens_shared(prefix + enc_tokens)
        inp = torch.tensor([enc_ids], dtype=torch.long, device=resolved_dev)

        if audio_config.use_spectral_cues:
            mel_batch, pitch_batch = extractor.extract_batch_spectral_patches(
                audio, int(sr), chunk
            )
        else:
            mel_batch, pitch_batch = extractor.extract_batch_mels(audio, int(sr), chunk)
        mel_batch = mel_batch.to(resolved_dev)
        pitch_batch = pitch_batch.to(resolved_dev)

        with torch.no_grad():
            audio_emb = model.audio_extractor(mel_batch, pitch_batch).unsqueeze(0)
            out = model.generate(
                input_ids=inp,
                audio_embeddings=audio_emb,
                max_length=512,
                num_beams=4,
                do_sample=False,
                eos_token_id=tokenizer.shared_token_to_id["<eos>"],
                pad_token_id=tokenizer.shared_token_to_id["<pad>"],
                logits_processor=LogitsProcessorList([processor]),
            )
        dec_tokens = tokenizer.shared_to_decoder_tokens(out[0].cpu().tolist())
        chunk_priors = _extract_chunk_tab_priors(
            model, tokenizer, inp, audio_emb, out[:1], chunk, proc_open
        )
        tab_preds: list[tuple[int, int]] = []
        for tok in dec_tokens:
            if tok.startswith("TAB<") and tok.endswith(">"):
                s_str, f_str = tok[4:-1].split(",")
                tab_preds.append((int(s_str), int(f_str)))

        aligned = _align_chunk_predictions(chunk, tab_preds, proc_open)
        c_len = len(chunk)
        for local_idx, pred_sf in enumerate(aligned):
            global_idx = chunk_start + local_idx
            left_m = c_len if chunk_start == 0 else local_idx
            right_m = c_len if chunk_end == len(midi_notes) else (c_len - 1 - local_idx)
            margin = float(min(left_m, right_m))
            w_prior = margin + 1.0
            if chunk_priors[local_idx]:
                for k_sf, p_val in chunk_priors[local_idx].items():
                    pooled_priors[global_idx][k_sf] = pooled_priors[global_idx].get(
                        k_sf, 0.0
                    ) + w_prior * float(p_val)
                pooled_weights[global_idx] += w_prior
            if margin > best_margins[global_idx]:
                best_margins[global_idx] = margin
                best_preds[global_idx] = pred_sf
                best_priors[global_idx] = chunk_priors[local_idx]

    for i in range(len(midi_notes)):
        if pooled_weights[i] > 0.0 and pooled_priors[i]:
            tot = sum(pooled_priors[i].values()) + 1e-12
            best_priors[i] = {k: round(v / tot, 4) for k, v in pooled_priors[i].items()}

    if priors_out_path is not None:
        payload = [
            {
                "t": round(float(n["start"]), 4),
                "d": round(float(n["duration"]), 4),
                "pitch": int(n["pitch"]),
                "probs": best_priors[i],
            }
            for i, n in enumerate(midi_notes)
        ]
        priors_out_path.parent.mkdir(parents=True, exist_ok=True)
        priors_out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    return [
        TabEvent(
            onset_sec=float(n["start"]),
            duration_sec=float(n["duration"]),
            string=int(s),
            fret=int(f),
            pitch=int(n["pitch"]),
        )
        for n, (s, f) in zip(midi_notes, best_preds, strict=True)
    ]
