"""Separate executed QA operations from verified review completion."""

from __future__ import annotations

from pathlib import Path
from typing import Any

RHYTHM_LISTENING_FILENAME = "rhythm_listening.zip"
KEYBOARD_LISTENING_FILENAME = "keyboard_listening.zip"
VOCAL_OCTAVE_LISTENING_FILENAME = "vocal_octave_listening.zip"


def describe_qa_completion(
    mode: str, *, local_model: str | None, audit: list[dict[str, Any]]
) -> dict[str, Any]:
    """Describe evidence conservatively without treating a packet as a review.

    Existing local reviewers can fall back after failed votes. Their aggregate
    reports do not attest complete coverage, so execution alone is not a
    completion receipt.
    """
    if mode not in {"none", "local", "frontier", "both"}:
        raise ValueError(f"Unknown QA mode: {mode}")
    local = "not_requested"
    if mode in {"local", "both"}:
        local_audit = [entry for entry in audit if "frontier_escalation" not in entry]
        local = "performed_unverified" if local_model and local_audit else "unavailable"
    frontier = "pending_review" if mode in {"frontier", "both"} else "not_requested"
    status = (
        "skipped"
        if mode == "none"
        else "pending_review"
        if frontier == "pending_review"
        else local
    )
    return {
        "mode": mode,
        "status": status,
        "completed": False,
        "local": local,
        "local_model": local_model,
        "frontier": frontier,
        "review_receipt": None,
    }


def bind_local_review(
    status: dict[str, Any],
    package: Path | None,
    audit: list[dict[str, Any]],
    *,
    vision: bool,
    deep: bool,
    techniques: bool,
) -> None:
    """Record requested work separately from observed votes and release approval."""
    import hashlib

    if status["mode"] == "none":
        return
    if package is not None and package.is_file():
        with package.open("rb") as stream:
            status["feedpak_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    if status["mode"] == "frontier":
        return
    passes: dict[str, dict[str, Any]] = {}
    if vision:
        sheets = [r for r in audit if "window" in r]
        passes["vision"] = dict(
            attempted=len(sheets),
            applied=sum(
                len(r["accepted"])
                if isinstance(r.get("accepted"), list)
                else int(r.get("accepted", 0))
                for r in sheets
            ),
        )
    if deep:
        report = next((r for r in audit if "windows_reviewed" in r), {})
        passes["deep"] = dict(
            attempted=report.get("windows_reviewed", 0),
            applied=report.get("total_accepted", 0),
            pending=report.get("split_jury_count"),
        )
    if techniques:
        tech: dict[str, Any] = next(
            (
                r["technique_adjudication"]
                for r in audit
                if "technique_adjudication" in r
            ),
            {},
        )
        details = tech.get("details", [])
        reviewed = sum(
            int(v.get("confirm_votes", 0)) + int(v.get("plain_votes", 0)) == 3
            for v in details
        )
        passes["techniques"] = dict(
            eligible=tech.get("candidate_count"),
            attempted=tech.get("audited", 0),
            reviewed=reviewed,
            abstained=len(details) - reviewed,
            pending=tech.get("split_jury_count"),
            applied=tech.get("pruned"),
        )
    status["requested_passes"] = list(passes)
    status["pass_observations"] = {
        name: dict(
            eligible=None,
            reviewed=None,
            abstained=None,
            pending=None,
            unavailable=not bool(status.get("local_model")),
        )
        | row
        for name, row in passes.items()
    }
