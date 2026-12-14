"""Reserve GPU execution around synchronous training entrypoints."""

from __future__ import annotations

from functools import wraps
from typing import Callable, ParamSpec, TypeVar

from src.orchestration.vram_manager import get_vram_manager

P = ParamSpec("P")
R = TypeVar("R")


def reserve_training_gpu(function: Callable[P, R]) -> Callable[P, R]:
    """Keep cooperating GPU stages excluded until the training call unwinds.

    The wrapped function remains responsible for native work and model cleanup.
    This reservation is not a free-memory check or an external-server guard.
    """

    @wraps(function)
    def reserved(*args: P.args, **kwargs: P.kwargs) -> R:
        with get_vram_manager().reserve_gpu_sync("crnn-training"):
            return function(*args, **kwargs)

    return reserved
