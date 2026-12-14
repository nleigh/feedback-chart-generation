"""Deliver a final chart only after verifying every requested review."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any
from zipfile import ZipFile

from src.packaging.publication import deliver_chart
from src.packaging.validation import validate_package


def _load(path: Path, digest: str) -> dict[str, Any]:
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("Review evidence changed")
    result = json.loads(data)
    if not isinstance(result, dict):
        raise ValueError("Malformed evidence")
    return result


def verify_local(receipt: dict[str, Any], digest: str, required: list[str]) -> None:
    """Reject incomplete, abstained, or unbound local coverage."""
    if (
        not receipt.get("model_id")
        or receipt.get("feedpak_sha256") != digest
        or receipt.get("verdict") != "playtest"
        or receipt.get("unresolved") != []
    ):
        raise ValueError("Incomplete local review")
    passes = receipt.get("passes", {})
    if not required or set(passes) != set(required):
        raise ValueError("Missing requested review passes")
    for name in required:
        row = passes[name]
        keys = (
            "eligible",
            "attempted",
            "reviewed",
            "abstained",
            "unavailable",
            "pending",
            "applied",
        )
        if any(
            not isinstance(row.get(k), int) or isinstance(row[k], bool) or row[k] < 0
            for k in keys
        ):
            raise ValueError("Invalid review counts")
        if (
            not row["eligible"] == row["attempted"] == row["reviewed"]
            or row["applied"] > row["reviewed"]
            or any(row[k] for k in ("abstained", "unavailable", "pending"))
        ):
            raise ValueError("Incomplete pass")
    if not any(row["reviewed"] for row in passes.values()):
        raise ValueError("No reviewed events")


def publish(plan: Path, expected: str, library: Path) -> Path:
    """Check a pinned operator approval, the original request and the final revision."""
    approval = _load(plan, expected)
    if (
        approval.get("decision") != "playtest"
        or not str(approval.get("reviewer") or "").strip()
    ):
        raise ValueError("Explicit approval required")

    def evidence(key: str) -> dict[str, Any]:
        return _load(plan.parent / approval[key], approval[key + "_sha256"])

    report = evidence("report")
    mode = report["qa_completion"]["mode"]
    if mode not in ("local", "frontier", "both") or report.get("qa_mode", mode) != mode:
        raise ValueError("Inconsistent review mode")
    source = plan.parent / approval["feedpak"]
    with source.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if (
        digest != approval["feedpak_sha256"]
        or report["qa_completion"].get("feedpak_sha256") != digest
    ):
        raise ValueError("Different review revision")
    with ZipFile(source) as z:
        validate_package(z)
    if mode in ("local", "both"):
        verify_local(
            evidence("local"), digest, report["qa_completion"]["requested_passes"]
        )
    if mode in ("frontier", "both"):
        receipt = evidence("frontier")
        if (
            not receipt.get("provider")
            or receipt["feedpak_sha256"] != digest
            or receipt["review"]["verdict"] != "playtest"
        ):
            raise ValueError("Frontier review did not clear this revision")
    return deliver_chart(
        source,
        dict(mode=mode, completed=True, verdict="playtest", feedpak_sha256=digest),
        library,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("--approved-sha256", required=True)
    parser.add_argument("--library", type=Path, required=True)
    args = parser.parse_args()
    print(publish(args.plan, args.approved_sha256, args.library))
