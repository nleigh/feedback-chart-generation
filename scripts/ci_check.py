"""CI validation gate for FeedPak packaging and frozen environment contracts."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import sys
import tempfile
import wave

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.check_public_scope import check_public_scope  # noqa: E402
from scripts.verify_frozen_environment import (  # noqa: E402
    verify_ci_workflow,
    verify_docker_environment,
    verify_lockfile,
)
from src.formatting.manifest_builder import build_manifest  # noqa: E402
from src.packaging.zipper import create_feedpak  # noqa: E402
from src.pipeline.health_check import verify_feedpak_archive  # noqa: E402

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)


def check_packaging_smoke() -> bool:
    """Create and validate a minimal canonical FeedPak without GPU dependencies."""
    with tempfile.TemporaryDirectory() as temporary_directory:
        root = Path(temporary_directory)
        stem = root / "guitar.wav"
        with wave.open(str(stem), "wb") as audio:
            audio.setnchannels(1)
            audio.setsampwidth(2)
            audio.setframerate(8000)
            audio.writeframes(b"\x00\x10\x00\xf0" * 4000)
        metadata = {
            "title": "CI Fixture",
            "duration": 1.0,
            "artist": "FeedBack Chart Generation",
            "arrangements": [
                {"file": "arrangements/lead.json", "name": "Lead", "type": "lead"}
            ],
            "stems": ["stems/guitar.wav"],
        }
        manifest_yaml = build_manifest(metadata)
        manifest_json = build_manifest(metadata, fmt="json")
        artifact = root / "smoke.feedpak"
        create_feedpak(
            str(artifact),
            manifest_yaml,
            {"arrangements/lead.json": json.dumps({"notes": []})},
            {"stems/guitar.wav": str(stem)},
            manifest_json_str=manifest_json,
        )
        errors = verify_feedpak_archive(artifact)
        if errors:
            logger.error(f"FeedPak smoke validation failed: {errors}")
            return False
        logger.info(f"Validated packaging smoke artifact: {artifact.name}")
        return True


def main() -> None:
    """Run packaging smoke test and optional full environment verification."""
    parser = argparse.ArgumentParser(description="CI quality and verification gates.")
    parser.add_argument(
        "--full", action="store_true", help="Run full suite of CI validations"
    )
    args = parser.parse_args()

    if not check_packaging_smoke():
        sys.exit(1)

    scope_violations = check_public_scope(PROJECT_ROOT)
    if scope_violations:
        logger.error(
            "Public scope check failed with %d violation(s): %s",
            len(scope_violations),
            scope_violations[0],
        )
        sys.exit(1)
    logger.info("Public scope check passed.")

    if args.full:
        logger.info("Running full CI packaging and environment verification...")
        if not (
            verify_lockfile() and verify_ci_workflow() and verify_docker_environment()
        ):
            logger.error("Environment verification failed.")
            sys.exit(1)
        logger.info("Full CI verification complete. All gates green.")


if __name__ == "__main__":
    main()
