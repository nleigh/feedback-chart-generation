from __future__ import annotations

from contextlib import asynccontextmanager
import json
from pathlib import Path

from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient
import pytest
import yaml

from src.api.auth import ServicePolicyMiddleware, get_principal, load_security_policy

TOKEN = "test-credential-with-at-least-32-characters"


@pytest.fixture(autouse=True)
def isolated_policy(monkeypatch: pytest.MonkeyPatch) -> None:
    """Isolate security configuration from the operator's environment."""
    for name in (
        "API_TOKEN",
        "API_TOKENS",
        "API_AUTH_REQUIRED",
        "API_PUBLIC_ORIGIN",
        "CORS_ORIGINS",
        "FORWARDED_ALLOW_IPS",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("PIPELINE_ENV", "development")
    monkeypatch.setenv("API_DEPLOYMENT_MODE", "local")


def _app() -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        load_security_policy()
        yield

    app = FastAPI(lifespan=lifespan)
    app.add_middleware(ServicePolicyMiddleware)

    @app.get("/who")
    async def who(owner: str = Depends(get_principal)) -> dict[str, str]:
        return {"owner": owner}

    @app.get("/healthz")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    return app


class TestSecurityPolicy:
    """Exercise peer, Host, Origin, credential and remote startup boundaries."""

    def test_local_anonymous_access_is_loopback_only(self) -> None:
        for peer, expected in [("127.0.0.1", 200), ("::1", 200), ("192.0.2.10", 403)]:
            with TestClient(
                _app(), base_url="http://localhost", client=(peer, 50000)
            ) as client:
                assert client.get("/who").status_code == expected
                assert (
                    client.get(
                        "/who", headers={"X-Forwarded-For": "127.0.0.1"}
                    ).status_code
                    == expected
                )

    @pytest.mark.parametrize(
        "headers",
        [
            {"Host": "evil.example"},
            {"Origin": "https://evil.example"},
            {"Origin": "null"},
        ],
    )
    def test_browser_and_host_boundaries(self, headers: dict[str, str]) -> None:
        with TestClient(
            _app(), base_url="http://localhost", client=("127.0.0.1", 50000)
        ) as client:
            assert client.get("/who", headers=headers).status_code == 403

    @pytest.mark.parametrize(
        "mapping", ['{"": "owner"}', '{"token": ""}', '{"token": 1}', "[]", "invalid"]
    )
    def test_invalid_mapping_cannot_enable_anonymous_mode(
        self, monkeypatch: pytest.MonkeyPatch, mapping: str
    ) -> None:
        monkeypatch.setenv("API_TOKENS", mapping)
        with pytest.raises(RuntimeError):
            load_security_policy()

    @pytest.mark.parametrize(
        "token", ["", "dev-token", "changeme-" + "x" * 40, "short-secret"]
    )
    def test_production_rejects_missing_or_known_credentials(
        self, monkeypatch: pytest.MonkeyPatch, token: str
    ) -> None:
        monkeypatch.setenv("PIPELINE_ENV", "production")
        monkeypatch.setenv("API_AUTH_REQUIRED", "false")
        monkeypatch.setenv("API_TOKEN", token)
        with pytest.raises(RuntimeError):
            with TestClient(_app()):
                pytest.fail("Unsafe production configuration started")

    @pytest.mark.parametrize(
        "origin,proxies",
        [
            ("", "127.0.0.1"),
            ("http://charts.example", "127.0.0.1"),
            ("https://charts.example", ""),
            ("https://charts.example", "*"),
            ("https://charts.example", "0.0.0.0/0"),
        ],
    )
    def test_remote_requires_explicit_tls_and_proxy_boundary(
        self, monkeypatch: pytest.MonkeyPatch, origin: str, proxies: str
    ) -> None:
        monkeypatch.setenv("API_DEPLOYMENT_MODE", "remote")
        monkeypatch.setenv("API_TOKEN", TOKEN)
        monkeypatch.setenv("API_PUBLIC_ORIGIN", origin)
        monkeypatch.setenv("FORWARDED_ALLOW_IPS", proxies)
        with pytest.raises(RuntimeError):
            load_security_policy()

    def test_remote_tls_and_owner_authentication(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("API_DEPLOYMENT_MODE", "remote")
        monkeypatch.setenv("API_TOKENS", json.dumps({TOKEN: "alice"}))
        monkeypatch.setenv("API_PUBLIC_ORIGIN", "https://charts.example")
        monkeypatch.setenv("FORWARDED_ALLOW_IPS", "127.0.0.1")
        with TestClient(
            _app(), base_url="https://charts.example", client=("192.0.2.10", 50000)
        ) as client:
            assert client.get("/who").status_code == 401
            assert client.get(
                "/who", headers={"Authorization": "Bearer " + TOKEN}
            ).json() == {"owner": "alice"}
            assert (
                client.get(
                    "http://charts.example/who",
                    headers={
                        "Authorization": "Bearer " + TOKEN,
                        "X-Forwarded-Proto": "https",
                    },
                ).status_code
                == 403
            )
            assert TOKEN not in client.get("/healthz").text

    def test_invalid_runtime_configuration_fails_closed_without_secrets(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        with TestClient(
            _app(), base_url="http://localhost", client=("127.0.0.1", 50000)
        ) as client:
            monkeypatch.setenv("API_AUTH_REQUIRED", "true")
            result = client.get("/who")
            assert result.status_code == 503
            assert result.json() == {
                "detail": "Service security policy rejected this request"
            }


class TestPrivateCompose:
    """Check default published endpoints and isolated backend membership."""

    def test_only_loopback_endpoints_are_published(self) -> None:
        compose = yaml.safe_load(Path("docker-compose.yml").read_text())
        services = compose["services"]
        for name, service in services.items():
            for port in service.get("ports", []):
                assert port.startswith("127.0.0.1:"), name
        for name in ("redis", "llama-server"):
            assert not services[name].get("ports")
            assert services[name]["networks"] == ["backend"]
        assert compose["networks"]["backend"]["internal"] is True
        environment = services["api"]["environment"]
        assert "API_AUTH_REQUIRED=true" in environment
        assert not any("dev-token" in entry for entry in environment)
        assert "65536" in services["api"]["command"]
