from __future__ import annotations

import base64
from dataclasses import dataclass
import hmac
import ipaddress
import json
import os
from urllib.parse import urlsplit

from fastapi import Header, HTTPException, WebSocket
from starlette.datastructures import Headers
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send


@dataclass(frozen=True)
class SecurityPolicy:
    """Validated credentials and transport boundaries for one service mode."""

    mode: str
    tokens: dict[str, str]
    required: bool
    origins: tuple[str, ...]
    hosts: frozenset[str]


def _origin(value: str, *, secure: bool) -> str:
    parsed = urlsplit(value)
    if (
        parsed.scheme not in (("https",) if secure else ("http", "https"))
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
        or parsed.path not in ("", "/")
        or parsed.query
        or parsed.fragment
        or "*" in value
    ):
        raise RuntimeError(
            "Configure exact HTTP(S) origins; remote origins require HTTPS"
        )
    try:
        parsed.port
    except ValueError as exc:
        raise RuntimeError("Invalid origin port") from exc
    return value.rstrip("/")


def load_security_policy() -> SecurityPolicy:
    """Validate deployment settings without including secret values in errors."""
    production = os.environ.get("PIPELINE_ENV", "development").lower() == "production"
    mode = os.environ.get("API_DEPLOYMENT_MODE", "remote" if production else "local")
    if mode not in ("local", "remote"):
        raise RuntimeError("API_DEPLOYMENT_MODE must be local or remote")
    raw_required = os.environ.get("API_AUTH_REQUIRED", "false").lower()
    if raw_required not in ("true", "false"):
        raise RuntimeError("API_AUTH_REQUIRED must be true or false")
    required = production or mode == "remote" or raw_required == "true"
    mapping = os.environ.get("API_TOKENS", "").strip()
    single = os.environ.get("API_TOKEN", "").strip()
    if mapping and single:
        raise RuntimeError("Configure API_TOKENS or API_TOKEN, not both")
    try:
        tokens = (
            json.loads(mapping)
            if mapping
            else ({single: "local-user"} if single else {})
        )
    except ValueError as exc:
        raise RuntimeError(
            "API_TOKENS must be a JSON object mapping tokens to owners"
        ) from exc
    if not isinstance(tokens, dict) or any(
        not isinstance(token, str)
        or not token.strip()
        or token != token.strip()
        or len(token) > 1024
        or not isinstance(owner, str)
        or not owner.strip()
        for token, owner in tokens.items()
    ):
        raise RuntimeError(
            "Credentials must map nonempty token strings to owner strings"
        )
    if required and not tokens:
        raise RuntimeError("This deployment requires explicit API credentials")
    if production or mode == "remote":
        if any(
            len(token) < 32
            or token.lower().startswith(("dev-token", "your_", "changeme"))
            for token in tokens
        ):
            raise RuntimeError(
                "Production credentials require generated secrets of at least 32 characters"
            )
    public_origin = os.environ.get("API_PUBLIC_ORIGIN", "").strip()
    if mode == "remote":
        if not public_origin:
            raise RuntimeError(
                "Remote mode requires API_PUBLIC_ORIGIN and TLS termination"
            )
        public_origin = _origin(public_origin, secure=True)
        trusted = os.environ.get("FORWARDED_ALLOW_IPS", "").strip()
        if not trusted:
            raise RuntimeError("Remote mode requires explicit trusted TLS proxy IPs")
        try:
            for value in trusted.split(","):
                network = ipaddress.ip_network(value.strip(), strict=False)
                if network.prefixlen == 0:
                    raise ValueError("unrestricted proxy trust")
        except ValueError as exc:
            raise RuntimeError(
                "FORWARDED_ALLOW_IPS must name bounded proxy IPs/networks"
            ) from exc
    default_origins = (
        public_origin
        if mode == "remote"
        else (
            "http://localhost:5173,http://127.0.0.1:5173,"
            "http://localhost:3000,http://127.0.0.1:3000,"
            "http://localhost:8000,http://127.0.0.1:8000"
        )
    )
    origins = tuple(
        _origin(value.strip(), secure=mode == "remote")
        for value in os.environ.get("CORS_ORIGINS", default_origins).split(",")
        if value.strip()
    )
    local_studio_origin = os.environ.get("RS_LOCAL_STUDIO_ORIGIN", "")
    if mode == "local" and local_studio_origin:
        local_studio_origin = _origin(local_studio_origin, secure=False)
        if urlsplit(local_studio_origin).hostname in {"localhost", "127.0.0.1", "::1"}:
            origins = tuple(dict.fromkeys((*origins, local_studio_origin)))
    if not origins:
        raise RuntimeError("At least one explicit browser origin is required")
    hosts = (
        frozenset({urlsplit(public_origin).hostname or ""})
        if mode == "remote"
        else frozenset({"localhost", "127.0.0.1", "::1"})
    )
    return SecurityPolicy(mode, tokens, required, origins, hosts)


def _loopback(scope: Scope) -> bool:
    client = scope.get("client")
    try:
        return bool(client) and ipaddress.ip_address(client[0]).is_loopback
    except ValueError:
        return False


def check_transport(scope: Scope, policy: SecurityPolicy) -> None:
    """Enforce local peer, Host, Origin and remote TLS boundaries."""
    headers = Headers(scope=scope)
    liveness = scope.get("path") in ("/health", "/healthz") and _loopback(scope)
    if liveness:
        return
    hosts = headers.getlist("host")
    try:
        hostname = urlsplit("//" + hosts[0]).hostname if len(hosts) == 1 else None
    except ValueError:
        hostname = None
    if hostname not in policy.hosts:
        raise HTTPException(403, "Host is not permitted for this deployment")
    if policy.mode == "local" and not policy.tokens and not _loopback(scope):
        raise HTTPException(403, "Unauthenticated local mode requires a loopback peer")
    if policy.mode == "remote" and scope.get("scheme") not in ("https", "wss"):
        raise HTTPException(403, "Remote access requires trusted TLS termination")
    origins = headers.getlist("origin")
    if (scope["type"] == "websocket" and len(origins) != 1) or (
        origins and (len(origins) != 1 or origins[0] not in policy.origins)
    ):
        raise HTTPException(403, "Origin is not permitted")


def _principal(
    authorization: str | None, policy: SecurityPolicy, *, force: bool = False
) -> str:
    if not policy.tokens and not policy.required and not force:
        return "local-user"
    if (
        not authorization
        or not authorization.startswith("Bearer ")
        or len(authorization) > 1031
    ):
        raise HTTPException(401, "Bearer token required")
    import hashlib

    supplied_digest = hashlib.sha256(
        authorization.removeprefix("Bearer ").encode("utf-8")
    ).digest()
    matched_owner: str | None = None
    for token, owner in policy.tokens.items():
        token_digest = hashlib.sha256(token.encode("utf-8")).digest()
        if hmac.compare_digest(supplied_digest, token_digest):
            matched_owner = owner
    if matched_owner is not None:
        return matched_owner
    raise HTTPException(401, "Invalid bearer token")


async def get_principal(authorization: str | None = Header(default=None)) -> str:
    """Authenticate an HTTP request and return its stable owner identifier."""
    return _principal(authorization, load_security_policy())


def websocket_principal(websocket: WebSocket) -> tuple[str, str | None]:
    """Authenticate before accept, supporting headers or a browser subprotocol."""
    policy = load_security_policy()
    check_transport(websocket.scope, policy)
    authorization = websocket.headers.get("authorization")
    protocols = websocket.scope.get("subprotocols", [])
    credentials = [value[7:] for value in protocols if value.startswith("bearer.")]
    protocol = None
    if credentials:
        if (
            authorization
            or len(credentials) != 1
            or "feedback.v1" not in protocols
            or len(credentials[0]) > 1400
        ):
            raise HTTPException(401, "Invalid WebSocket credentials")
        try:
            token = base64.b64decode(
                credentials[0] + "=" * (-len(credentials[0]) % 4),
                altchars=b"-_",
                validate=True,
            ).decode("utf-8")
        except (ValueError, UnicodeError) as exc:
            raise HTTPException(401, "Invalid WebSocket credentials") from exc
        authorization = "Bearer " + token
        protocol = "feedback.v1"
    return _principal(authorization, policy, force=True), protocol


class ServicePolicyMiddleware:
    """Apply transport policy even to unauthenticated operator endpoints."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return
        try:
            check_transport(scope, load_security_policy())
        except (RuntimeError, HTTPException) as exc:
            status = exc.status_code if isinstance(exc, HTTPException) else 503
            if scope["type"] == "websocket":
                await send({"type": "websocket.close", "code": 4000 + status})
            else:
                await JSONResponse(
                    {"detail": "Service security policy rejected this request"},
                    status_code=status,
                )(scope, receive, send)
            return
        await self.app(scope, receive, send)
