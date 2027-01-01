from __future__ import annotations

import importlib
import inspect
import pickle
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from typing import Any
from unittest.mock import MagicMock

import pytest
import torch

from src.ml import whisperx_runner
from src.models.checkpoint_state import load_checkpoint_state


class DisallowedCheckpointValue:
    """Harmless pickle global intentionally absent from the safe allowlist."""


class TestWhisperXLoaderPolicy:
    """Exercise real deserialization while simulated WhisperX work is active."""

    def test_import_preserves_loader_policy(self) -> None:
        original_load = torch.load
        original_source = inspect.getsourcefile
        original_globals = torch.serialization.get_safe_globals().copy()
        importlib.reload(whisperx_runner)
        assert torch.load is original_load
        assert inspect.getsourcefile is original_source
        assert torch.serialization.get_safe_globals() == original_globals

    @pytest.mark.parametrize("stage", ["load_model", "transcribe", "load_align_model"])
    @pytest.mark.parametrize("fail", [False, True])
    def test_concurrent_checkpoint_rejection(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stage: str, fail: bool
    ) -> None:
        checkpoint = tmp_path / "disallowed.pt"
        torch.save({"value": DisallowedCheckpointValue()}, checkpoint)
        entered, release = Event(), Event()
        backend = MagicMock()
        model = backend.load_model.return_value
        model.transcribe.return_value = {
            "language": "en",
            "segments": [{"text": "hello", "start": 0.0, "end": 1.0}],
        }
        backend.load_align_model.return_value = ("align", {})
        backend.align.return_value = {"segments": [], "word_segments": []}
        target = model.transcribe if stage == "transcribe" else getattr(backend, stage)
        result = target.return_value

        def pause(*args: Any, **kwargs: Any) -> Any:
            entered.set()
            if not release.wait(10):
                raise TimeoutError("Test did not release the WhisperX operation")
            if fail:
                raise RuntimeError("Simulated dependency failure")
            return result

        target.side_effect = pause
        monkeypatch.setattr(whisperx_runner, "whisperx", backend)
        monkeypatch.setattr(whisperx_runner, "_can_use_cuda", lambda: False)
        original_load = torch.load
        original_source = inspect.getsourcefile
        original_globals = torch.serialization.get_safe_globals().copy()

        def assert_rejected() -> None:
            with pytest.raises(pickle.UnpicklingError, match="Unsupported global"):
                torch.load(checkpoint, map_location="cpu", weights_only=True)
            with pytest.raises(pickle.UnpicklingError, match="Unsupported global"):
                load_checkpoint_state(torch.nn.Linear(1, 1), checkpoint)

        assert_rejected()
        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(whisperx_runner.transcribe_lyrics, "unused.wav")
            try:
                assert entered.wait(10)
                assert_rejected()
                assert torch.load is original_load
                assert inspect.getsourcefile is original_source
                assert torch.serialization.get_safe_globals() == original_globals
            finally:
                release.set()
            if fail and stage != "load_align_model":
                with pytest.raises(RuntimeError, match="Simulated dependency failure"):
                    future.result(timeout=10)
            else:
                assert isinstance(future.result(timeout=10), list)
        assert_rejected()
        assert torch.load is original_load
        assert torch.serialization.get_safe_globals() == original_globals
