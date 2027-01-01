from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import ParamSpec, TypeVar

P = ParamSpec("P")
R = TypeVar("R")


async def cancel_and_drain(work: asyncio.Task[object]) -> None:
    """Stop an owned task once and preserve cleanup failures across cancellation."""
    from src.orchestration.owned_directory import cleanup_is_uncertain

    work.cancel()
    cancelled = None
    while not work.done():
        try:
            await asyncio.wait({work})
        except asyncio.CancelledError as exc:
            cancelled = exc
    if not work.cancelled():
        error = work.exception()
        if error is not None and cleanup_is_uncertain(error):
            raise error
    if cancelled is not None:
        raise cancelled


async def run_owned_call(
    function: Callable[P, R], *args: P.args, **kwargs: P.kwargs
) -> R:
    """Defer cancellation until the submitted native call has actually exited."""
    pending = asyncio.create_task(asyncio.to_thread(function, *args, **kwargs))
    return await wait_owned_task(pending)


async def wait_owned_task(
    pending: asyncio.Task[R], *, on_cancel: Callable[[], None] | None = None
) -> R:
    """Signal shutdown once and wait for owned work even on repeated cancellation."""
    try:
        return await asyncio.shield(pending)
    except asyncio.CancelledError as cancelled:
        if on_cancel is not None:
            on_cancel()
        while not pending.done():
            try:
                await asyncio.wait({pending})
            except asyncio.CancelledError:
                continue
        if not pending.cancelled():
            raise cancelled from pending.exception()
        raise
