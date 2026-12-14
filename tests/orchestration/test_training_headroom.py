"""Verify memory admission without allocating CUDA or loading model weights."""

from __future__ import annotations

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src.orchestration import training_headroom as module


@pytest.fixture
def probes(monkeypatch):
    """Provide explicit RAM, CUDA and server-state measurements."""
    ram = Mock(return_value=SimpleNamespace(available=module.MIN_RAM_BYTES))
    cuda = Mock(return_value=(module.MIN_VRAM_BYTES, 32 * module.GIB))
    absent = Mock()
    monkeypatch.setitem(sys.modules, "psutil", SimpleNamespace(virtual_memory=ram))
    monkeypatch.setitem(
        sys.modules, "torch", SimpleNamespace(cuda=SimpleNamespace(mem_get_info=cuda))
    )
    monkeypatch.setattr(module, "ensure_server_absent", absent)
    return ram, cuda, absent


class TestTrainingHeadroom:
    """Require sufficient measured capacity and fail closed on unavailable probes."""

    @pytest.mark.parametrize("device", ["cpu", "gpu"])
    def test_exact_floors_are_admitted(self, probes, device):
        _, cuda, absent = probes
        result = module.require_training_headroom(device)
        assert result["available_ram_bytes"] == module.MIN_RAM_BYTES
        if device == "gpu":
            absent.assert_called_once_with(8080)
            cuda.assert_called_once_with(0)
            assert result["available_vram_bytes"] == module.MIN_VRAM_BYTES
        else:
            cuda.assert_not_called()
            absent.assert_not_called()
            assert result["available_vram_bytes"] is None

    @pytest.mark.parametrize("value", [0, module.MIN_RAM_BYTES - 1, -1, True, None])
    def test_bad_ram_prevents_cuda_probe(self, probes, value):
        ram, cuda, absent = probes
        ram.return_value.available = value
        with pytest.raises(RuntimeError):
            module.require_training_headroom("gpu")
        cuda.assert_not_called()
        absent.assert_not_called()

    def test_existing_server_prevents_cuda_probe(self, probes):
        _, cuda, absent = probes
        absent.side_effect = RuntimeError("existing server")
        with pytest.raises(RuntimeError, match="existing server"):
            module.require_training_headroom("gpu")
        cuda.assert_not_called()

    @pytest.mark.parametrize(
        "measurement",
        [
            (0, 32 * module.GIB),
            (module.MIN_VRAM_BYTES - 1, 32 * module.GIB),
            (-1, 1),
            (2, 1),
            (True, 1),
            (1, None),
        ],
    )
    def test_bad_vram_refuses_training(self, probes, measurement):
        _, cuda, _ = probes
        cuda.return_value = measurement
        with pytest.raises(RuntimeError):
            module.require_training_headroom("gpu")

    @pytest.mark.parametrize("probe_index", [0, 1, 2])
    def test_failed_probe_cannot_admit(self, probes, probe_index):
        probes[probe_index].side_effect = OSError("probe failed")
        with pytest.raises((OSError, RuntimeError)):
            module.require_training_headroom("gpu")

    @pytest.mark.parametrize("device", ["auto", "cuda", "mps", "tpu", ""])
    def test_unresolved_accelerator_is_rejected(self, probes, device):
        with pytest.raises(ValueError, match="resolved"):
            module.require_training_headroom(device)
        for probe in probes:
            probe.assert_not_called()
