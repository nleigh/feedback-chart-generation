"""Verify locked dependency graph, CI workflow, and Docker environment contracts."""

from __future__ import annotations

import argparse
import logging
import sys
import tomllib
from pathlib import Path

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)


def verify_lockfile() -> bool:
    """Validate root pyproject.toml and uv.lock consistency."""
    pyproject_path = Path("pyproject.toml")
    uv_lock_path = Path("uv.lock")

    if not pyproject_path.is_file():
        logger.error("Missing pyproject.toml")
        return False

    if not uv_lock_path.is_file():
        logger.error("Missing uv.lock")
        return False

    try:
        with open(pyproject_path, "rb") as f:
            pyproject_data = tomllib.load(f)
        with open(uv_lock_path, "rb") as f:
            lock_data = tomllib.load(f)
    except Exception as e:
        logger.error(f"Failed to parse configuration files: {e}")
        return False

    project = pyproject_data.get("project", {})
    req_python = project.get("requires-python", "")
    if "3.11" not in req_python:
        logger.error(f"Requires-Python must specify 3.11 compatibility: {req_python}")
        return False

    packages = lock_data.get("package", [])
    if len(packages) < 10:
        logger.error(f"uv.lock contains fewer packages than expected: {len(packages)}")
        return False

    pkg_names = {pkg.get("name") for pkg in packages}
    required_pkgs = {"torch", "pydantic", "fastapi", "numpy", "scipy"}
    missing = required_pkgs - pkg_names
    if missing:
        logger.error(f"uv.lock is missing core dependencies: {missing}")
        return False

    logger.info(f"Verified lockfile with {len(packages)} locked packages.")
    return True


def verify_ci_workflow() -> bool:
    """Verify CI workflow adheres to the locked environment specification."""
    ci_path = Path(".github/workflows/ci.yml")
    if not ci_path.is_file():
        logger.error("Missing .github/workflows/ci.yml")
        return False

    ci_text = ci_path.read_text(encoding="utf-8")
    if "3.11" not in ci_text:
        logger.error("CI workflow does not target Python 3.11")
        return False

    if "pytest" not in ci_text:
        logger.error("CI workflow does not run pytest suite")
        return False

    if "ci_check.py" not in ci_text:
        logger.error("CI workflow does not run packaging/environment gate")
        return False

    logger.info("CI workflow contract verified.")
    return True


def verify_docker_environment() -> bool:
    """Verify Dockerfile uses frozen dependency specification."""
    dockerfile_path = Path("Dockerfile")
    if not dockerfile_path.is_file():
        logger.error("Missing Dockerfile")
        return False

    docker_text = dockerfile_path.read_text(encoding="utf-8")
    if "python3.11" not in docker_text:
        logger.error("Dockerfile does not install python3.11")
        return False

    if "pyproject.toml" not in docker_text:
        logger.error("Dockerfile does not copy pyproject.toml")
        return False

    if "COPY uv.lock" not in docker_text or not any(
        line.startswith("RUN uv sync ") and "--locked" in line.split()
        for line in docker_text.splitlines()
    ):
        logger.error("Dockerfile must copy uv.lock and install with uv sync --locked")
        return False

    logger.info("Dockerfile environment contract verified.")
    return True


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify frozen environment across local, CI, and Docker."
    )
    parser.add_argument("--check-ci", action="store_true", help="Validate CI workflow")
    parser.add_argument(
        "--check-docker", action="store_true", help="Validate Dockerfile"
    )
    args = parser.parse_args()

    success = verify_lockfile()
    if args.check_ci:
        success = success and verify_ci_workflow()
    if args.check_docker:
        success = success and verify_docker_environment()

    if not success:
        logger.error("Environment verification failed.")
        sys.exit(1)

    logger.info("All environment verification checks passed.")


if __name__ == "__main__":
    main()
