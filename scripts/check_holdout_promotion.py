"""Check the paired reserved-artist evaluation before promoting chart defaults."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re
from statistics import mean
from typing import Any

RESERVED = (
    Path(__file__).resolve().parents[1]
    / "configs/training/reserved_holdout_identities.json"
)
METRICS = (
    "pitch_f1_50ms",
    "onset_f1_50ms",
    "string_fret_f1_50ms",
    "sustain_f1",
    "bend_f1",
)
TIMING_METRIC = "onset_timing_error_p99_ms"
NPS_METRIC = "local_nps_p95"


def _case_metric(case: dict[str, Any], variant: str, metric: str) -> float | None:
    payload = case.get(variant)
    if not isinstance(payload, dict):
        return None
    value = payload.get(metric)
    if type(value) not in (float, int) or not math.isfinite(value):
        return None
    return float(value)


def _timing_gate_issues(
    cases: list[dict[str, Any]], max_p99_onset_ms: float
) -> list[str]:
    issues = []
    for index, case in enumerate(cases):
        value = _case_metric(case, "candidate", TIMING_METRIC)
        if value is None:
            issues.append(
                f"Case {index}: missing candidate {TIMING_METRIC} "
                "for the --max-p99-onset-ms tail gate"
            )
        elif value > max_p99_onset_ms:
            issues.append(
                f"Case {index}: candidate {TIMING_METRIC} {value:.2f} ms exceeds "
                f"--max-p99-onset-ms {max_p99_onset_ms:.2f} ms"
            )
    return issues


def _nps_gate_issues(
    cases: list[dict[str, Any]], max_nps_p95_regression: float
) -> list[str]:
    issues = []
    baseline_values: list[float] = []
    candidate_values: list[float] = []
    for index, case in enumerate(cases):
        baseline = _case_metric(case, "baseline", NPS_METRIC)
        candidate = _case_metric(case, "candidate", NPS_METRIC)
        if baseline is None or candidate is None:
            issues.append(
                f"Case {index}: missing baseline/candidate {NPS_METRIC} "
                "for the --max-nps-p95-regression gate"
            )
            continue
        baseline_values.append(baseline)
        candidate_values.append(candidate)
    if issues or not baseline_values:
        return issues
    baseline_mean = mean(baseline_values)
    candidate_mean = mean(candidate_values)
    if candidate_mean > baseline_mean * (1.0 + max_nps_p95_regression) + 1e-9:
        issues.append(
            f"{NPS_METRIC} regressed from {baseline_mean:.4f} to "
            f"{candidate_mean:.4f} (limit {max_nps_p95_regression:.4f} relative)"
        )
    return issues


def evaluate(
    receipt: dict[str, Any],
    reserved: list[dict[str, Any]],
    *,
    max_p99_onset_ms: float | None = None,
    max_nps_p95_regression: float | None = None,
) -> list[str]:
    """Return evidence and regression errors for one paired holdout receipt.

    The optional ``max_p99_onset_ms`` and ``max_nps_p95_regression`` gates
    consume the additive ``onset_timing_error_p99_ms`` and ``local_nps_p95``
    score keys; receipts without them still validate unchanged against the
    original four-metric comparison when neither gate is requested.
    """
    expected = {row["archive_sha256"] for row in reserved}
    if not expected or len(expected) != len(reserved):
        return ["Reserved cohort must be nonempty and unique"]
    cases = receipt.get("cases")
    if not isinstance(cases, list) or len(cases) != len(expected):
        return ["Expected one paired case per reserved archive"]
    if (
        any(not isinstance(row, dict) for row in cases)
        or {row.get("archive_sha256") for row in cases} != expected
    ):
        return ["Paired cases must match the reserved archive digests"]
    for label in (
        "baseline_id",
        "candidate_id",
        "independence_receipt",
        "listening_receipt",
    ):
        if not isinstance(receipt.get(label), str) or not receipt[label].strip():
            return [f"Missing {label}"]
    if receipt["baseline_id"] == receipt["candidate_id"]:
        return ["Baseline and candidate must be distinct versioned runs"]

    issues = []
    for metric in METRICS:
        values = {}
        for variant in ("baseline", "candidate"):
            scores = [
                row[variant].get(metric) if isinstance(row.get(variant), dict) else None
                for row in cases
            ]
            if any(
                type(score) not in (float, int)
                or not math.isfinite(score)
                or not 0 <= score <= 1
                for score in scores
            ):
                return [f"Missing or invalid {variant} scores for {metric}"]
            values[variant] = mean(scores)
        if values["candidate"] + 1e-9 < values["baseline"]:
            issues.append(
                f"{metric} regressed from {values['baseline']:.6f} to {values['candidate']:.6f}"
            )
    votes = [row.get("playability") for row in cases]
    if any(vote not in ("baseline", "candidate", "tie") for vote in votes):
        issues.append("Each case requires a blind playability verdict")
    elif votes.count("baseline") > votes.count("candidate"):
        issues.append("Blind playability favored the baseline")
    if max_p99_onset_ms is not None:
        issues.extend(_timing_gate_issues(cases, max_p99_onset_ms))
    if max_nps_p95_regression is not None:
        issues.extend(_nps_gate_issues(cases, max_nps_p95_regression))
    return issues


def _read_reserved(path: Path) -> list[dict[str, Any]]:
    reserved = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(reserved, list) or not reserved:
        raise ValueError("Expected a nonempty JSON array of reserved identities")

    seen = set()
    for row in reserved:
        digest = row.get("archive_sha256") if isinstance(row, dict) else None
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError("Each reserved identity needs a lowercase SHA-256 digest")
        if digest in seen:
            raise ValueError("Reserved identities contain a duplicate archive digest")
        seen.add(digest)
    return reserved


def verify_evidence(receipt: dict[str, Any], directory: Path) -> None:
    """Require content-bound, paired audit records for CLI promotion."""
    import hashlib

    for key in ("independence_receipt", "listening_receipt"):
        name = receipt.get(key)
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"Missing {key}")
        data = (directory / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != receipt.get(key + "_sha256"):
            raise ValueError(f"Digest mismatch: {key}")
        evidence = json.loads(data)
        if not isinstance(evidence, dict) or any(
            evidence.get(k) != receipt.get(k) for k in ("baseline_id", "candidate_id")
        ):
            raise ValueError(f"Unpaired evidence: {key}")
        cases = receipt.get("cases", [])
        if key == "listening_receipt":
            votes = {c["archive_sha256"]: c["playability"] for c in cases}
            if (
                evidence.get("blind") is not True
                or evidence.get("playability") != votes
            ):
                raise ValueError("Missing or inconsistent blind votes")
        elif evidence.get("independent") is not True or evidence.get(
            "archives"
        ) != sorted(c["archive_sha256"] for c in cases):
            raise ValueError("Incomplete independence audit")


def main(argv: list[str] | None = None) -> None:
    """Return a nonzero status when the paired evaluation fails promotion."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    parser.add_argument(
        "--reserved-identities",
        type=Path,
        default=RESERVED if RESERVED.is_file() else None,
        help="Path to the frozen local JSON manifest of reserved archive identities.",
    )
    parser.add_argument(
        "--max-p99-onset-ms",
        type=float,
        default=None,
        help=(
            "Optional tail gate: reject when any candidate case reports "
            "onset_timing_error_p99_ms above this limit"
        ),
    )
    parser.add_argument(
        "--max-nps-p95-regression",
        type=float,
        default=None,
        help=(
            "Optional tail gate: reject when the mean candidate local_nps_p95 "
            "exceeds the mean baseline by more than this relative fraction"
        ),
    )
    args = parser.parse_args(argv)
    if args.reserved_identities is None:
        parser.error("Supply the frozen local cohort with --reserved-identities")
    for name, value in (
        ("--max-p99-onset-ms", args.max_p99_onset_ms),
        ("--max-nps-p95-regression", args.max_nps_p95_regression),
    ):
        if value is not None and (not math.isfinite(value) or value < 0):
            parser.error(f"{name} must be finite and nonnegative")
    try:
        receipt = json.loads(args.receipt.read_text(encoding="utf-8"))
        if not isinstance(receipt, dict):
            raise ValueError("Expected an evaluation receipt object")
        reserved = _read_reserved(args.reserved_identities)
        verify_evidence(receipt, args.receipt.parent)
        issues = evaluate(
            receipt,
            reserved,
            max_p99_onset_ms=args.max_p99_onset_ms,
            max_nps_p95_regression=args.max_nps_p95_regression,
        )
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps({"passed": not issues, "issues": issues}, indent=2))
    raise SystemExit(bool(issues))


if __name__ == "__main__":
    main()
