"""Tests for architecture consistency between documentation, Compose, and models."""

from __future__ import annotations

from pathlib import Path

import yaml


class TestArchitectureConsistency:
    """Validate documented ports, services, and core documentation files."""

    def test_docker_compose_service_contracts(self) -> None:
        compose_path = Path("docker-compose.yml")
        assert compose_path.is_file()

        with open(compose_path, encoding="utf-8") as f:
            compose = yaml.safe_load(f)

        services = compose.get("services", {})
        assert "api" in services
        assert "worker" in services
        assert "redis" in services
        assert "llama-server" in services

    def test_agents_guidelines_consistency(self) -> None:
        agents_md = Path("AGENTS.md")
        assert agents_md.is_file()
        text = agents_md.read_text(encoding="utf-8")

        assert "3.11" in text
        assert "ROADMAP.md" in text
