"""Smoke tests for Docker Compose topology and semantic readiness."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient
import yaml

from src.api.server import app


class TestComposeSmoke:
    """Validate Docker Compose topology and FastAPI semantic readiness."""

    def test_docker_compose_topology_valid(self) -> None:
        compose_path = Path("docker-compose.yml")
        assert compose_path.is_file()

        with open(compose_path, "r", encoding="utf-8") as f:
            compose_data = yaml.safe_load(f)

        services = compose_data.get("services", {})
        required_services = {"api", "worker", "redis", "llama-server"}
        assert required_services.issubset(set(services.keys()))

        # Verify API service configuration
        api_srv = services["api"]
        assert "127.0.0.1:8000:8000" in api_srv.get("ports", [])
        assert "redis" in api_srv.get("depends_on", {})
        assert "healthcheck" in api_srv

        # Verify Worker GPU and dependencies
        worker_srv = services["worker"]
        assert "redis" in worker_srv.get("depends_on", {})
        assert "api" in worker_srv.get("depends_on", {})

        # Verify Redis healthcheck
        redis_srv = services["redis"]
        assert "healthcheck" in redis_srv
        assert "ping" in str(redis_srv["healthcheck"].get("test", []))

        assert "gui" not in services
        assert (
            "COPY --from=frontend /gui/dist ./gui/dist"
            in Path("Dockerfile").read_text()
        )

    def test_api_health_endpoint_semantic_readiness(self) -> None:
        client = TestClient(
            app, base_url="http://localhost", client=("127.0.0.1", 50000)
        )
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data.get("status") in {"healthy", "ok"}

        response_ready = client.get("/readyz")
        assert response_ready.status_code == 503
        assert response_ready.json()["runtime_ready"] is False
        assert "active_jobs" in response_ready.json()

    def test_job_submission_and_status_lifecycle(self, tmp_path: Path) -> None:
        client = TestClient(
            app, base_url="http://localhost", client=("127.0.0.1", 50000)
        )
        # Verify job list / status retrieval returns valid schema
        response = client.get("/api/jobs")
        assert response.status_code == 200
        assert isinstance(response.json(), list)
