from __future__ import annotations

from collections.abc import Iterator
import gc
import os
from pathlib import Path
import sys
import tempfile

import pytest

if "CI" in os.environ:
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

if "PYTEST_XDIST_WORKER" in os.environ:
    worker = os.environ["PYTEST_XDIST_WORKER"]
    cache = Path(tempfile.gettempdir()) / "chart-numba" / f"{worker}-{os.getpid()}"
    os.environ["NUMBA_CACHE_DIR"] = str(cache)

os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")
os.environ.setdefault("TORCH_DYNAMO_DISABLE", "1")
os.environ.setdefault("WANDB_MODE", "disabled")


_GC_FULL_INTERVAL = 50
_gc_test_counter = 0


@pytest.fixture
def isolated_recipe_assets(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep long-recording fixtures independent of installed model libraries."""
    from src.pipeline import recipe_assets

    monkeypatch.setattr(
        recipe_assets, "resolve_models_dir", lambda: tmp_path / "models"
    )
    monkeypatch.setattr(recipe_assets, "resolve_tart_trial", lambda: tmp_path / "trial")


@pytest.fixture(autouse=True)
def clean_memory_cache() -> Iterator[None]:
    """Free the PyTorch GPU cache each test; run a full GC periodically.

    Only touches torch when it is already imported, so workers that never load
    the ML stack do not pay the ~1s torch import cost just for hygiene. The GPU
    cache is freed only when a CUDA context actually exists.
    """
    global _gc_test_counter
    yield
    torch_module = sys.modules.get("torch")
    if torch_module is not None:
        try:
            cuda = getattr(torch_module, "cuda", None)
            if cuda is not None and cuda.is_initialized():
                cuda.empty_cache()
        except Exception:
            pass
    _gc_test_counter += 1
    if _gc_test_counter >= _GC_FULL_INTERVAL:
        _gc_test_counter = 0
        gc.collect()


@pytest.fixture(scope="session", autouse=True)
def isolated_gpu_reservations(
    tmp_path_factory: pytest.TempPathFactory,
) -> Iterator[None]:
    """Keep each test worker independent of live GPU services and other workers."""
    from src.orchestration.vram_manager import VRAMManager

    previous_path = os.environ.get("FEEDBACK_GPU_LOCK_PATH")
    previous_instance = VRAMManager._instance
    os.environ["FEEDBACK_GPU_LOCK_PATH"] = str(
        tmp_path_factory.mktemp("gpu-reservations") / "gpu.lock"
    )
    VRAMManager._instance = None
    try:
        yield
    finally:
        VRAMManager._instance = previous_instance
        if previous_path is None:
            os.environ.pop("FEEDBACK_GPU_LOCK_PATH", None)
        else:
            os.environ["FEEDBACK_GPU_LOCK_PATH"] = previous_path
