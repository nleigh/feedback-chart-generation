from __future__ import annotations

import asyncio
from dataclasses import dataclass, field

from src.ml.demucs_runner import separate_stems, unload_model
from src.ml.separator_backend import SeparatorBackend, validate_separator_outputs
from src.orchestration.native_work import run_native_work


@dataclass
class DemucsTask:
    """Represents a single Demucs stem-separation job queued for GPU processing.

    Attributes
    ----------
    audio_path : str
        Absolute or relative path to the input audio file.
    result_future : asyncio.Future[dict[str, str]]
        Future that will resolve to the resulting stem-path dictionary on
        success.  If processing fails, the exception is stored via
        ``set_exception`` and will be re-raised when the future is awaited
        or ``.result()`` is called.
    """

    audio_path: str
    result_future: asyncio.Future[dict[str, str]] = field(repr=False)


class GPUWorker:
    """Single-concurrency async worker that drains an :class:`asyncio.Queue` of
    :class:`DemucsTask` instances and processes them one at a time.

    Because Demucs models consume large amounts of VRAM, this worker enforces
    strict serialisation -- only one task is in-flight at any moment.

    Attributes
    ----------
    queue : asyncio.Queue
        Shared task queue populated by callers via :meth:`enqueue`.
    """

    def __init__(self, *, backend: SeparatorBackend | None = None) -> None:
        self._backend = backend
        self.queue: asyncio.Queue[DemucsTask | None] = asyncio.Queue()
        # Use the global VRAM manager instead of a local lock
        from src.orchestration.vram_manager import get_vram_manager

        self._lock = get_vram_manager().semaphore

    @property
    def uses_default_separator(self) -> bool:
        """Whether this worker uses the fingerprinted built-in Demucs backend."""
        return self._backend is None

    async def enqueue(self, audio_path: str) -> asyncio.Future[dict[str, str]]:
        """Submit an audio file for stem separation.

        Parameters
        ----------
        audio_path:
            Path to the audio file to process.

        Returns
        -------
        asyncio.Future[dict[str, str]]
            Future that will resolve to the stem paths dict (or
            raise the exception that occurred during processing).
        """
        loop = asyncio.get_running_loop()
        future: asyncio.Future[dict[str, str]] = loop.create_future()
        task = DemucsTask(audio_path=audio_path, result_future=future)
        await self.queue.put(task)
        return future

    def stop(self) -> None:
        """Signal the worker to exit after draining the current task."""
        self.queue.put_nowait(None)

    async def process(self) -> None:
        """Main worker loop.

        Drains tasks from the queue serially.  For each task the
        :attr:`DemucsTask.result_future` is set with either the result
        dictionary or the exception that was raised.  The loop exits
        when it receives the sentinel ``None`` value injected by
        :meth:`stop`.
        """
        while True:
            item = await self.queue.get()

            if item is None:
                self.queue.task_done()
                break

            try:
                if item.result_future.cancelled():
                    continue
                async with self._lock:
                    if item.result_future.cancelled():
                        continue
                    result = await self._handle(item.audio_path)
                if not item.result_future.done():
                    item.result_future.set_result(result)
            except asyncio.CancelledError:
                item.result_future.cancel()
                raise
            except Exception as exc:
                if not item.result_future.done():
                    item.result_future.set_exception(exc)
            finally:
                self.queue.task_done()

    async def _handle(self, audio_path: str) -> dict[str, str]:
        """Runs the Demucs source separation model via a background thread.

        This prevents the heavy blocking PyTorch execution from starving
        the main asyncio event loop.
        """

        def separate_and_release() -> dict[str, str]:
            backend = self._backend
            if backend is not None:
                try:
                    unload_model()
                    backend.release()
                    stems = backend.separate(audio_path)
                    validate_separator_outputs(audio_path, stems)
                    return stems
                finally:
                    backend.release()
            try:
                unload_model()
                return separate_stems(audio_path)
            finally:
                unload_model()

        return await run_native_work(separate_and_release)
