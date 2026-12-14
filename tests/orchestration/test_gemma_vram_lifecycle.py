"""Tests for Gemma and cross-service GPU VRAM lifecycle coordination."""

from __future__ import annotations

import pytest

from src.orchestration.vram_manager import get_vram_manager


class TestGemmaVRAMLifecycle:
    """Validate mutual exclusion, timeout, and release across models."""

    @pytest.mark.asyncio
    async def test_exclusive_gpu_reservation(self) -> None:
        vm = get_vram_manager()

        async with vm.reserve_gpu("demucs", vram_estimate_mb=2000) as res1:
            assert res1.model_name == "demucs"
            assert len(vm.get_active_reservations()) == 1

            # Second reservation should block or timeout if concurrency is 1
            if vm._max_workers == 1:
                with pytest.raises(RuntimeError, match="GPU reservation timeout"):
                    async with vm.reserve_gpu(
                        "gemma", vram_estimate_mb=4000, timeout_seconds=0.1
                    ):
                        pass

        # After exiting block, reservations are clean
        assert len(vm.get_active_reservations()) == 0

    @pytest.mark.asyncio
    async def test_exception_cleanup_releases_semaphore(self) -> None:
        vm = get_vram_manager()

        with pytest.raises(ValueError, match="Inference failure"):
            async with vm.reserve_gpu("crnn", vram_estimate_mb=500):
                raise ValueError("Inference failure")

        assert len(vm.get_active_reservations()) == 0
