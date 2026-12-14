"""Exercise training admission before work and through cleanup."""

from __future__ import annotations

import inspect

import pytest

from src.orchestration.training_reservation import reserve_training_gpu
from src.orchestration.vram_manager import get_vram_manager


class TestTrainingReservation:
    """Check wrapped work cannot escape the shared reservation lifecycle."""

    @pytest.mark.parametrize("fails", [False, True])
    def test_reservation_covers_function_and_cleanup(self, fails: bool) -> None:
        manager = get_vram_manager()
        observations = []

        @reserve_training_gpu
        def train(value: int) -> int:
            try:
                observations.append(manager.get_active_reservations()[0]["model_name"])
                if fails:
                    raise ValueError("training failed")
                return value
            finally:
                observations.append(manager.semaphore.locked())

        assert list(inspect.signature(train).parameters) == ["value"]
        if fails:
            with pytest.raises(ValueError, match="training failed"):
                train(7)
        else:
            assert train(7) == 7
        assert observations == ["crnn-training", True]
        assert manager.get_active_reservations() == []

    def test_admission_failure_prevents_training(self, monkeypatch) -> None:
        manager = get_vram_manager()
        called = []

        def refuse(*args, **kwargs):
            raise RuntimeError("admission refused")

        monkeypatch.setattr(manager, "reserve_gpu_sync", refuse)

        @reserve_training_gpu
        def train() -> None:
            called.append(True)

        with pytest.raises(RuntimeError, match="admission refused"):
            train()
        assert called == []
