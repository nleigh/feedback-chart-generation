"""Score independent local and in-chat reviews of the same frozen chart packet."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import statistics
from typing import Any


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_bytes())


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _index(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    indexed = {row["id"]: row for row in rows}
    if len(rows) != len(indexed):
        raise ValueError("Duplicate case ID")
    return indexed


def score_reviews(
    packet_path: Path, reference_path: Path, receipt_paths: list[Path]
) -> dict[str, Any]:
    """Verify packet identities and report accuracy, coverage, and false approvals."""
    packet = _load(packet_path)
    packet_sha = _sha256(packet_path)
    reference_sha = _sha256(reference_path)
    if packet["reference_sha256"] != reference_sha:
        raise ValueError("Reference does not match the packet's withheld commitment")
    cases = _index(packet["cases"])
    reference = _index(_load(reference_path)["judgments"])
    if not cases or cases.keys() != reference.keys():
        raise ValueError("Reference must cover precisely the frozen cases")
    for case in cases.values():
        start, end = case["window"]
        if not (math.isfinite(start) and math.isfinite(end) and 0 <= start < end):
            raise ValueError(f"Invalid evidence window for {case['id']}")
        evidence = case["evidence"]
        if not evidence:
            raise ValueError(f"Missing evidence for {case['id']}")
        for asset in evidence.values():
            path = packet_path.parent / asset["path"]
            if _sha256(path) != asset["sha256"]:
                raise ValueError(f"Changed packet asset for {case['id']}: {path}")
    reviewers = []
    for receipt_path in receipt_paths:
        receipt = _load(receipt_path)
        if receipt["packet_sha256"] != packet_sha:
            raise ValueError(f"Review used a different packet: {receipt_path}")
        decisions = _index(receipt["decisions"])
        if decisions.keys() - cases.keys():
            raise ValueError(f"Review contains unknown cases: {receipt_path}")
        statuses: Counter[str] = Counter()
        outcomes: list[dict[str, Any]] = []
        latencies = []
        costs = []
        for case_id, case in cases.items():
            decision = decisions.get(case_id, {"disposition": "pending_response"})
            disposition = decision["disposition"]
            if disposition not in ("verdict", "abstention", "pending_response"):
                raise ValueError(f"Unknown review disposition for {case_id}")
            statuses[disposition] += 1
            for field, values in (("latency_sec", latencies), ("cost", costs)):
                value = decision.get(field)
                if value is not None:
                    if not math.isfinite(value) or value < 0:
                        raise ValueError(f"Invalid {field} for {case_id}")
                    values.append(value)
            if disposition != "verdict":
                continue
            cited = decision.get("evidence", [])
            if not cited or any(key not in case["evidence"] for key in cited):
                raise ValueError(f"Verdict lacks valid source evidence for {case_id}")
            raw = decision["verdict"]
            display_map = case.get("display_map")
            if display_map is not None and raw not in display_map:
                raise ValueError(
                    f"Verdict does not match a displayed label for {case_id}"
                )
            actual = display_map[raw] if display_map is not None else raw
            expected = reference[case_id]["verdict"]
            outcomes.append(
                {
                    "id": case_id,
                    "task": case["task"],
                    "verdict": actual,
                    "correct": actual == expected,
                    "false_approval": (
                        actual != expected
                        and actual in case.get("approval_verdicts", [])
                    ),
                    "evidence": cited,
                }
            )
        answered = statuses["verdict"]
        reviewers.append(
            {
                "route": receipt["route"],
                "model_id": receipt["model_id"],
                "receipt_sha256": _sha256(receipt_path),
                "coverage": answered / len(cases),
                "accuracy_on_answered": (
                    sum(row["correct"] for row in outcomes) / answered
                    if answered
                    else None
                ),
                "false_approvals": sum(row["false_approval"] for row in outcomes),
                "dispositions": dict(statuses),
                "median_latency_sec": statistics.median(latencies)
                if latencies
                else None,
                "latency_samples": len(latencies),
                "reported_cost": sum(costs) if costs else None,
                "cost_samples": len(costs),
                "cost_currency": receipt.get("cost_currency"),
                "outcomes": outcomes,
            }
        )
    return {
        "packet_sha256": packet_sha,
        "reference_sha256": reference_sha,
        "cases": len(cases),
        "reviewers": reviewers,
    }


def main() -> None:
    """Read a frozen case manifest, its reference, and independent review receipts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packet", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("receipts", type=Path, nargs="+")
    args = parser.parse_args()
    print(
        json.dumps(score_reviews(args.packet, args.reference, args.receipts), indent=2)
    )


if __name__ == "__main__":
    main()
