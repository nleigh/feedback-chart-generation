from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
from typing import Any

import pytest

from scripts.publish_reviewed_chart import publish
from tests.package_fixtures import write_package


@pytest.mark.parametrize("mode", ["local", "both", "frontier"])
def test_approved_delivery(tmp_path: Path, mode: str) -> None:
    package = tmp_path / "chart.feedpak"
    write_package(package, title="test")
    digest = sha256(package.read_bytes()).hexdigest()
    dest = tmp_path / "library"
    dest.mkdir()
    approval: dict[str, Any] = dict(
        feedpak=package.name,
        feedpak_sha256=digest,
        reviewer="operator",
        decision="playtest",
    )

    def bind(name: str, data: dict[str, Any]) -> None:
        path = tmp_path / (name + ".json")
        path.write_text(json.dumps(data))
        approval[name] = path.name
        approval[name + "_sha256"] = sha256(path.read_bytes()).hexdigest()

    bind(
        "report",
        dict(
            qa_completion=dict(
                mode=mode, feedpak_sha256=digest, requested_passes=["vision"]
            )
        ),
    )
    bind(
        "frontier",
        dict(
            provider="session", feedpak_sha256=digest, review=dict(verdict="playtest")
        ),
    )
    coverage = dict(
        eligible=10,
        attempted=10,
        reviewed=10,
        abstained=0,
        unavailable=0,
        pending=0,
        applied=1,
    )
    bind(
        "local",
        dict(
            feedpak_sha256=digest,
            verdict="playtest",
            passes=dict(vision=coverage),
            model_id="fixture",
            unresolved=[],
        ),
    )
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps(approval))
    pinned = sha256(plan.read_bytes()).hexdigest()
    evidence = tmp_path / ("local.json" if mode == "local" else "frontier.json")
    raw = evidence.read_bytes()
    evidence.write_bytes(raw + b" ")
    with pytest.raises(ValueError, match="evidence changed"):
        publish(plan, pinned, dest)
    assert not list(dest.iterdir())
    evidence.write_bytes(raw)
    assert publish(plan, pinned, dest).read_bytes() == package.read_bytes()
