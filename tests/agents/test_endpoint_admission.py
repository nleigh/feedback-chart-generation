"""Exercise endpoint discovery with bounded HTTP streams, never model inference."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable
import json
from typing import Any
from unittest.mock import Mock

import httpx
import pytest

from src.agents import multimodal_qa as qa


class Stream(httpx.AsyncByteStream):
    """Serve controlled chunks and record response cleanup."""

    def __init__(self, content: bytes, wait: asyncio.Event | None = None) -> None:
        self.content = content
        self.wait = wait
        self.started = asyncio.Event()
        self.closed = False

    async def __aiter__(self) -> AsyncIterator[bytes]:
        self.started.set()
        if self.wait is not None:
            await self.wait.wait()
        yield self.content

    async def aclose(self) -> None:
        """Record cleanup on acceptance, rejection, timeout or cancellation."""
        self.closed = True


@pytest.fixture
def install(monkeypatch: pytest.MonkeyPatch) -> Callable[..., None]:
    """Install a real HTTPX client backed by a controlled transport."""
    client = httpx.AsyncClient

    def configure(handler: Callable[[httpx.Request], httpx.Response]) -> None:
        monkeypatch.setattr(
            qa.httpx,
            "AsyncClient",
            lambda **kwargs: client(transport=httpx.MockTransport(handler), **kwargs),
        )

    return configure


class TestEndpointAdmission:
    """Require a model catalog rather than an arbitrary successful HTTP page."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "catalog",
        [
            {"data": [{"id": "C:/AI/models/gemma.gguf", "owned_by": "llamacpp"}]},
            {"data": [{"id": "one"}, {"id": "two"}]},
        ],
    )
    async def test_valid_catalog(
        self, install: Callable[..., None], catalog: Any
    ) -> None:
        stream = Stream(json.dumps(catalog).encode())

        def handler(request: httpx.Request) -> httpx.Response:
            assert request.method == "GET"
            assert request.url.path == "/v1/models"
            assert request.headers["accept-encoding"] == "identity"
            return httpx.Response(200, stream=stream)

        install(handler)
        assert await qa.is_vllm_service_available("http://model/v1/") is True
        assert stream.closed

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "content",
        [
            b"<html>ready</html>",
            b"null",
            b"[]",
            b"{}",
            b'{"data":[]}',
            b'{"data":{}}',
            b'{"data":[{}]}',
            b'{"data":[null]}',
            b'{"data":[{"id":1}]}',
            b'{"data":[{"id":" "}]}',
            b'{"data":[{"id":"x"},{"id":"x"}]}',
        ],
    )
    async def test_invalid_catalog(
        self, install: Callable[..., None], content: bytes
    ) -> None:
        stream = Stream(content)
        install(lambda _: httpx.Response(200, stream=stream))
        assert await qa.is_vllm_service_available("http://model/v1") is False
        assert stream.closed

    @pytest.mark.asyncio
    @pytest.mark.parametrize("size,expected", [(65536, True), (65537, False)])
    async def test_response_size_boundary(
        self, install: Callable[..., None], size: int, expected: bool
    ) -> None:
        payload = b'{"data":[{"id":"model"}]}'
        stream = Stream(payload + b" " * (size - len(payload)))
        install(lambda _: httpx.Response(200, stream=stream))
        assert await qa.is_vllm_service_available("http://model/v1") is expected
        assert stream.closed

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "status,headers",
        [
            (503, {}),
            (302, {"location": "http://other/v1/models"}),
            (200, {"content-encoding": "gzip"}),
        ],
    )
    async def test_bad_status_or_encoding(
        self, install: Callable[..., None], status: int, headers: dict[str, str]
    ) -> None:
        stream = Stream(b"not read")
        install(lambda _: httpx.Response(status, headers=headers, stream=stream))
        assert await qa.is_vllm_service_available("http://model/v1") is False
        assert not stream.started.is_set()
        assert stream.closed

    @pytest.mark.asyncio
    async def test_total_deadline_closes_slow_stream(
        self, install: Callable[..., None]
    ) -> None:
        stream = Stream(b"never arrives", asyncio.Event())
        install(lambda _: httpx.Response(200, stream=stream))
        assert (
            await qa.is_vllm_service_available("http://model/v1", timeout=0.05) is False
        )
        assert stream.closed

    @pytest.mark.asyncio
    async def test_cancellation_is_propagated(
        self, install: Callable[..., None]
    ) -> None:
        stream = Stream(b"never arrives", asyncio.Event())
        install(lambda _: httpx.Response(200, stream=stream))
        task = asyncio.create_task(
            qa.is_vllm_service_available("http://model/v1", timeout=5)
        )
        await asyncio.wait_for(stream.started.wait(), 1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert stream.closed

    @pytest.mark.asyncio
    @pytest.mark.parametrize("timeout", [0, -1, True, float("nan"), float("inf")])
    async def test_invalid_deadline(self, timeout: float) -> None:
        with pytest.raises(ValueError, match="positive and finite"):
            await qa.is_vllm_service_available("http://model/v1", timeout=timeout)

    @pytest.mark.asyncio
    async def test_discovery_skips_html_without_starting_server(
        self, install: Callable[..., None], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from src.agents import launch_llama_server

        start = Mock()
        monkeypatch.setattr(launch_llama_server, "launch_llama_server_daemon", start)
        visited = []

        def handler(request: httpx.Request) -> httpx.Response:
            visited.append(request.url.host)
            content = (
                b"<html>API UI</html>"
                if request.url.host == "wrong"
                else b'{"data":[{"id":"gemma"}]}'
            )
            return httpx.Response(200, stream=Stream(content))

        install(handler)
        assert (
            await qa.resolve_gemma_endpoint(["http://wrong/v1", "http://model/v1"])
            == "http://model/v1"
        )
        assert visited == ["wrong", "model"]
        start.assert_not_called()
