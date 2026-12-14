from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import ParamSpec, TypeVar

P = ParamSpec("P")
R = TypeVar("R")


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
