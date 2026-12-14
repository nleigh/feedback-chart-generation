"""Tests for CI packaging smoke check and frozen environment verification."""

from __future__ import annotations

from scripts.ci_check import check_packaging_smoke
from scripts.verify_frozen_environment import (
    verify_ci_workflow,
    verify_docker_environment,
    verify_lockfile,
)


class TestCIPipeline:
    """Validate CI smoke testing and environment contract gates."""

    def test_packaging_smoke_check(self) -> None:
        assert check_packaging_smoke() is True

    def test_frozen_environment_contracts(self) -> None:
        assert verify_lockfile() is True
        assert verify_ci_workflow() is True
        assert verify_docker_environment() is True
