from __future__ import annotations

import asyncio
from collections import deque
from tempfile import SpooledTemporaryFile

from fastapi import Depends, FastAPI, File, UploadFile
import pytest
from starlette import formparsers

from src.api.auth import get_principal
from src.api.body_limit import RequestBodyLimit


def _app(limit=512, timeout=1):
    app = FastAPI()
    app.add_middleware(RequestBodyLimit, max_bytes=limit, timeout_sec=timeout)
    accepted = []

    @app.post("/upload")
    async def upload(file: UploadFile = File(...), owner: str = Depends(get_principal)):
        content = await file.read()
        accepted.append(content)
        return {"bytes": len(content), "owner": owner}

    return app, accepted


async def _request(app, chunks, extra_headers=(), delay=0):
    messages = deque(
        {"type": "http.request", "body": chunk, "more_body": index < len(chunks) - 1}
        for index, chunk in enumerate(chunks)
    )
    responses, delivered = [], []

    async def receive():
        if delay:
            await asyncio.sleep(delay)
        message = messages.popleft()
        delivered.append(message)
        return message

    async def send(message):
        responses.append(message)

    await app(
        {
            "type": "http",
            "http_version": "1.1",
            "method": "POST",
            "path": "/upload",
            "raw_path": b"/upload",
            "query_string": b"",
            "scheme": "http",
            "server": ("fixture", 80),
            "client": ("fixture", 1),
            "headers": [
                (b"content-type", b"multipart/form-data; boundary=fixture"),
                *extra_headers,
            ],
        },
        receive,
        send,
    )
    return responses, delivered


PREFIX = b'--fixture\r\nContent-Disposition: form-data; name="file"; filename="data.bin"\r\nContent-Type: application/octet-stream\r\n\r\n'
SUFFIX = b"\r\n--fixture--\r\n"


class TestRequestBodyLimit:
    """Exercise the real multipart parser before route admission or authentication."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("authenticated", [False, True])
    @pytest.mark.parametrize("declared", [None, b"1"])
    async def test_chunked_limit_closes_partial_spool(
        self, monkeypatch, authenticated, declared
    ):
        monkeypatch.setenv("API_TOKEN", "fixture-token")
        monkeypatch.delenv("API_TOKENS", raising=False)
        spools = []

        def spool(**kwargs):
            handle = SpooledTemporaryFile(**kwargs)
            spools.append(handle)
            return handle

        monkeypatch.setattr(formparsers, "SpooledTemporaryFile", spool)
        app, accepted = _app()
        headers = [(b"authorization", b"Bearer fixture-token")] if authenticated else []
        if declared is not None:
            headers.append((b"content-length", declared))
        responses, delivered = await _request(
            app, [PREFIX + b"small", b"x" * 513, SUFFIX], headers
        )
        assert responses[0]["status"] == 413
        assert b"byte limit" in responses[1]["body"]
        assert len(delivered) == 2
        assert not accepted
        assert len(spools) == 1 and spools[0].closed
        assert (b"connection", b"close") in responses[0]["headers"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "headers,status",
        [
            ([(b"content-length", b"999")], 413),
            ([(b"content-length", b"-1")], 400),
            ([(b"content-length", b"1"), (b"content-length", b"2")], 400),
        ],
    )
    async def test_declared_rejection_never_reads_body(self, headers, status):
        app, accepted = _app()
        responses, delivered = await _request(app, [b"unused"], headers)
        assert responses[0]["status"] == status
        assert not delivered and not accepted

    @pytest.mark.asyncio
    async def test_authorized_small_upload_still_works(self, monkeypatch):
        monkeypatch.setenv("API_TOKEN", "fixture-token")
        monkeypatch.delenv("API_TOKENS", raising=False)
        app, accepted = _app()
        responses, _ = await _request(
            app,
            [PREFIX, b"authorized", SUFFIX],
            [(b"authorization", b"Bearer fixture-token")],
        )
        assert responses[0]["status"] == 200
        assert accepted == [b"authorized"]

    @pytest.mark.asyncio
    async def test_body_read_deadline_is_bounded(self):
        app, accepted = _app(timeout=0.01)
        responses, delivered = await _request(app, [PREFIX], delay=1)
        assert responses[0]["status"] == 408
        assert not delivered and not accepted

    @pytest.mark.asyncio
    @pytest.mark.parametrize("failure", ["deadline", "disconnect", "cancel"])
    async def test_interrupted_parser_closes_its_spool(self, monkeypatch, failure):
        spools = []

        def spool(**kwargs):
            handle = SpooledTemporaryFile(**kwargs)
            spools.append(handle)
            return handle

        monkeypatch.setattr(formparsers, "SpooledTemporaryFile", spool)
        app, accepted = _app(timeout=0.02)
        calls = 0
        responses = []

        async def receive():
            nonlocal calls
            calls += 1
            if calls == 1:
                return {
                    "type": "http.request",
                    "body": PREFIX + b"partial",
                    "more_body": True,
                }
            if failure == "cancel":
                raise asyncio.CancelledError
            if failure == "deadline":
                await asyncio.sleep(1)
            return {"type": "http.disconnect"}

        async def send(message):
            responses.append(message)

        scope = {
            "type": "http",
            "http_version": "1.1",
            "method": "POST",
            "path": "/upload",
            "query_string": b"",
            "headers": [(b"content-type", b"multipart/form-data; boundary=fixture")],
        }
        if failure == "cancel":
            with pytest.raises(asyncio.CancelledError):
                await app(scope, receive, send)
            assert not responses
        else:
            await app(scope, receive, send)
            assert responses[0]["status"] == (408 if failure == "deadline" else 400)
        assert len(spools) == 1 and spools[0].closed
        assert not accepted

    def test_server_installs_limit_before_route_parsing(self):
        from src.api import server

        layers = [m for m in server.app.user_middleware if m.cls is RequestBodyLimit]
        assert len(layers) == 1
        assert layers[0].kwargs["max_bytes"] == server.MAX_REQUEST_BODY_BYTES
