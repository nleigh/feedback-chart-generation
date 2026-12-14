"""Tests for frozen supply chain, lockfile integrity, and container installation."""

from __future__ import annotations

from pathlib import Path
import tomllib


class TestDependencyManifest:
    """Validate root lockfile, pyproject.toml, and container supply chain."""

    def test_pyproject_toml_structure(self) -> None:
        pyproject_path = Path("pyproject.toml")
        assert pyproject_path.is_file()

        with open(pyproject_path, "rb") as f:
            data = tomllib.load(f)

        project = data.get("project", {})
        assert project.get("name") == "feedback-chart-generation"
        assert "dependencies" in project
        assert "optional-dependencies" in project
        assert "ml" in project["optional-dependencies"]
        assert "dev" in project["optional-dependencies"]

    def test_uv_lock_exists_and_contains_packages(self) -> None:
        lock_path = Path("uv.lock")
        assert lock_path.is_file()

        with open(lock_path, "rb") as f:
            lock_data = tomllib.load(f)

        packages = lock_data.get("package", [])
        assert len(packages) > 10
        package_names = {pkg.get("name") for pkg in packages}
        assert "fastapi" in package_names
        assert "torch" in package_names
        assert "pydantic" in package_names

    def test_dockerfile_uses_frozen_supply_chain(self) -> None:
        dockerfile_path = Path("Dockerfile")
        assert dockerfile_path.is_file()
        content = dockerfile_path.read_text(encoding="utf-8")

        assert "COPY pyproject.toml" in content
        assert "uv" in content
