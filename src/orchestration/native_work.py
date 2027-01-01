"""Keep native work owned until it finishes, including during cancellation."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from contextvars import copy_context
from functools import partial
from typing import ParamSpec, TypeVar

P = ParamSpec("P")
T = TypeVar("T")


async def await_completion(work: asyncio.Future[T]) -> T:
    """Drain owned work before propagating cancellation to resource cleanup.

    Cancellation requests cannot stop a native thread. Repeated requests are
    deferred until completion, and any late exception is retrieved. Callers
    must retain their resource reservation around this await.
    """
    cancellation: asyncio.CancelledError | None = None
    while not work.done():
        try:
            await asyncio.shield(work)
        except asyncio.CancelledError as exc:
            cancellation = exc
        except Exception:
            break
    if cancellation is not None:
        if not work.cancelled():
            raise cancellation from work.exception()
        raise cancellation
    return work.result()


async def run_native_work(
    function: Callable[P, T], *args: P.args, **kwargs: P.kwargs
) -> T:
    """Run blocking work with context propagation and wait for native completion.

    The executor future is owned here rather than by a cancellable child task.
    Cancellation latency includes the remaining native operation duration.
    """
    context = copy_context()
    work = asyncio.get_running_loop().run_in_executor(
        None, context.run, partial(function, *args, **kwargs)
    )
    return await await_completion(work)
