from __future__ import annotations

import base64
import io
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest
import soundfile as sf
import torch

from src.agents import multimodal_qa as qa
from src.agents.gemma_client import GemmaClient, GemmaMultimodalRequest
from src.agents.gemma_runtime import _wav_bytes
from src.audio.gemma_preprocessing import (
    PREPROCESSING_CONTRACT_VERSION,
    load_gemma_audio,
    load_gemma_training_audio,
    prepare_gemma_audio,
)
from src.audio.gemma_transport import prepared_audio_wav


class TestGemmaAudioParity:
    """Check actual source waveforms through training and every inference encoder."""

    @pytest.mark.parametrize("rate", [8000, 16000, 22050, 44100, 48000])
    @pytest.mark.parametrize("channels", [1, 2])
    def test_identical_pcm_and_pitch_across_consumers(
        self, tmp_path: Path, rate: int, channels: int
    ) -> None:
        signal = 0.5 * np.sin(2 * np.pi * 440 * np.arange(rate) / rate)
        source = np.repeat(signal[:, None], channels, axis=1).astype(np.float32)
        path = tmp_path / "tone.wav"
        sf.write(path, source, rate, subtype="FLOAT")
        loaded, _ = sf.read(path, dtype="float32", always_2d=True)
        uri = qa.encode_audio_to_base64(torch.from_numpy(loaded.T), rate)
        qa_bytes = base64.b64decode(uri.split(",", 1)[1])
        payload = GemmaClient()._build_payload(
            GemmaMultimodalRequest(prompt="Listen", audio_path=path)
        )
        client_bytes = base64.b64decode(
            payload["messages"][0]["content"][0]["input_audio"]["data"]
        )
        training, evidence = load_gemma_training_audio(path, None)
        assert (
            qa_bytes == client_bytes == _wav_bytes(path) == prepared_audio_wav(training)
        )
        assert (
            evidence["preprocessing_contract_version"] == PREPROCESSING_CONTRACT_VERSION
        )
        decoded, output_rate = sf.read(io.BytesIO(qa_bytes))
        assert output_rate == 16000
        assert decoded.shape == (16000,)
        assert np.argmax(np.abs(np.fft.rfft(decoded))) == 440

    def test_crops_before_preparing_and_retains_last_source_frame(self) -> None:
        source = torch.zeros((2, 44100 * 2))
        source[:, 44100:] = 0.5
        raw = base64.b64decode(
            qa.encode_audio_to_base64(source, 44100, 1, 2).split(",")[1]
        )
        decoded, rate = sf.read(io.BytesIO(raw))
        assert rate == 16000 and len(decoded) == 16000
        assert np.mean(decoded) == pytest.approx(0.5, abs=0.001)
        tiny = torch.full((1, 13), 0.5)
        actual = base64.b64decode(qa.encode_audio_to_base64(tiny, 44100).split(",")[1])
        expected = prepared_audio_wav(prepare_gemma_audio(tiny.numpy().T, 44100))
        assert actual == expected

    @pytest.mark.parametrize(
        "start,end",
        [(-1, 1), (0, 2), (1, 1), (True, 1), (0, float("nan")), (0, 0.00001)],
    )
    def test_invalid_crops_fail(self, start: float, end: float) -> None:
        with pytest.raises(ValueError):
            qa.encode_audio_to_base64(torch.zeros((1, 8000)), 8000, start, end)

    @pytest.mark.parametrize("kind", ["long", "nan", "empty"])
    def test_bad_audio_fails_in_every_inference_encoder(
        self, tmp_path: Path, kind: str
    ) -> None:
        samples = np.zeros((31 * 8000 if kind == "long" else 8000, 1), dtype=np.float32)
        if kind == "nan":
            samples[0, 0] = np.nan
        if kind == "empty":
            samples = samples[:0]
        path = tmp_path / "invalid.wav"
        sf.write(path, samples, 8000, subtype="FLOAT")
        for encode in (
            lambda: load_gemma_audio(path),
            lambda: _wav_bytes(path),
            lambda: GemmaClient()._build_payload(
                GemmaMultimodalRequest(prompt="Listen", audio_path=path)
            ),
            lambda: qa.encode_audio_to_base64(torch.from_numpy(samples.T), 8000),
        ):
            with pytest.raises(ValueError):
                encode()

    def test_over_range_samples_are_normalized_without_integer_wraparound(self) -> None:
        prepared = prepare_gemma_audio(np.full((160, 2), 2.0), 16000)
        decoded, _ = sf.read(io.BytesIO(prepared_audio_wav(prepared)))
        assert np.all(decoded > 0.99)
        with pytest.raises(ValueError):
            prepared_audio_wav(np.full(160, 2.0))

    def test_opposite_channels_cancel_before_resampling(self) -> None:
        signal = np.sin(np.arange(8000, dtype=np.float64))
        stereo = np.column_stack((signal, -signal))
        assert not prepare_gemma_audio(stereo, 8000).any()

    @pytest.mark.parametrize("rate", [True, 0, -1, 16000.0, 192001])
    def test_invalid_source_rates_are_rejected(self, rate: int) -> None:
        with pytest.raises(ValueError):
            prepare_gemma_audio(np.zeros((100, 1)), rate)
        with pytest.raises(ValueError):
            qa.encode_audio_to_base64(torch.zeros((1, 100)), rate)

    @pytest.mark.asyncio
    async def test_qa_loop_uses_decoded_rate_and_records_source_crop(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        path = tmp_path / "source.wav"
        sf.write(path, np.full(44100, 0.25), 44100)
        monkeypatch.setattr(
            qa, "is_vllm_service_available", AsyncMock(return_value=True)
        )
        monkeypatch.setattr(
            qa.sf, "info", lambda *a: SimpleNamespace(samplerate=8000, frames=1)
        )

        async def stream():
            yield SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        delta=SimpleNamespace(
                            content='{"removed_indices": [], "modifications": [], "added_notes": [], "confidence": 0.9}',
                            reasoning_content=None,
                        )
                    )
                ]
            )

        client = MagicMock()
        client.close = AsyncMock()
        client.models.list = AsyncMock(return_value=SimpleNamespace(data=[]))
        client.chat.completions.create = AsyncMock(
            side_effect=lambda **kwargs: stream()
        )
        monkeypatch.setattr(qa, "AsyncOpenAI", lambda **kwargs: client)
        events = []

        async def emit(kind, data):
            events.append((kind, data))

        await qa.perform_qa_pass(str(path), [], progress_callback=emit)
        payload = client.chat.completions.create.call_args.kwargs
        raw = base64.b64decode(
            payload["messages"][1]["content"][0]["input_audio"]["data"]
        )
        decoded, rate = sf.read(io.BytesIO(raw))
        assert rate == 16000 and len(decoded) == 16000
        evidence = next(
            data["audio_evidence"] for _, data in events if "audio_evidence" in data
        )
        assert evidence["source_sample_rate"] == 44100
        assert evidence["source_start_frame"] == 0
        assert evidence["source_end_frame"] == 44100
        assert evidence["reception_status"] == "unverified"
