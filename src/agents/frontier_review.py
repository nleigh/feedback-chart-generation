"""Submit a bounded tab review or record a completed in-session review."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Annotated, Any, Literal
from zipfile import ZipFile

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from src.agents.frontier_qa import FrontierQAConfig, resolve_frontier_qa_config
from src.ml.tab_note_utils import (
    note_dur,
    note_fret,
    note_pitch,
    note_string,
    note_time,
)
from src.models.chord_events import flatten_chord_notes
from src.pipeline.stem_cache import file_digest
from src.packaging.validation import validate_package, read_archive_document
from src.models.chart import STANDARD_E_TUNING
from src.pipeline.chart_options import FRONTIER_PROVIDERS

_Text = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)
]


class Finding(BaseModel):
    """One time-localized observation and a suggested action."""

    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    time: float = Field(ge=0)
    role: Literal["lead", "bass", "rhythm"]
    evidence: _Text
    action: _Text


class Review(BaseModel):
    """A completed assessment may still require changes or abstain."""

    model_config = ConfigDict(extra="forbid", strict=True)
    verdict: Literal["playtest", "revise", "abstain"]
    findings: list[Finding] = Field(min_length=1, max_length=40)
    limitations: _Text


class SessionReview(Review):
    """A session reviewer attests the exact version they inspected."""

    reviewer: _Text
    feedpak_sha256: str = Field(pattern="^[0-9a-f]{64}$")


def _tab(archive: ZipFile) -> dict[str, Any]:
    parts = {}
    manifest = read_archive_document(
        archive,
        "manifest.yaml" if "manifest.yaml" in archive.namelist() else "manifest.json",
    )
    entries: dict[str, dict[str, Any]] = {}
    for candidate in manifest["arrangements"]:
        role = candidate.get("type", "lead")
        if role not in {"lead", "bass", "rhythm"}:
            continue
        if role == "rhythm" and candidate["file"] == "arrangements/bass.json":
            role = "bass"
        if role not in entries or candidate["file"] == f"arrangements/{role}.json":
            entries[role] = candidate
    for role, entry in entries.items():
        arr = read_archive_document(archive, entry["file"])
        bass_shift = 12 if entry.get("type") == "bass" else 0
        opened = [
            base + offset + entry["capo"] - bass_shift
            for base, offset in zip(STANDARD_E_TUNING, entry["tuning"])
        ]
        parts[role] = [
            [
                round(note_time(n), 4),
                note_string(n),
                note_fret(n),
                round(note_dur(n), 4),
                note_pitch(n, opened),
            ]
            for n in flatten_chord_notes(arr)
        ]
    if not any(parts.values()):
        raise ValueError("Frontier review requires a playable guitar or bass part")
    return parts


def _submit(cfg: FrontierQAConfig, payload: str) -> tuple[Review, str]:
    import httpx

    prompt = (
        "Review every supplied tab part for playability, suspicious repeated attacks, "
        "sustain collisions, octave changes and awkward grips. Rows are onset seconds, "
        "string (lowest is 0), fret, sustain seconds, MIDI. Attribution rows are time, "
        "pitch, guitar, fused, piano, other and vocals dB. Flags require listening. "
        "You have no audio. Return only a JSON object with verdict (playtest, revise, "
        "or abstain), limitations (nonempty text), and findings (1-40 objects, each "
        "with numeric time in seconds, role matching a part, evidence and action as "
        "nonempty text). Include a checked passage even when no change is needed.\n"
        + payload
    )
    body: dict[str, Any] = {
        "model": cfg.model,
        "messages": [{"role": "user", "content": prompt}],
    }
    if cfg.provider == "anthropic":
        endpoint = "messages"
        body["max_tokens"] = 4096
        headers = {"x-api-key": cfg.api_key, "anthropic-version": "2023-06-01"}
    else:
        endpoint = "chat/completions"
        body["max_completion_tokens" if cfg.provider == "openai" else "max_tokens"] = (
            4096
        )
        headers = {"Authorization": f"Bearer {cfg.api_key}"}
        body["response_format"] = {"type": "json_object"}
    try:
        response = httpx.post(
            f"{cfg.api_base.rstrip('/')}/{endpoint}",
            json=body,
            headers=headers,
            timeout=120,
            follow_redirects=False,
        )
        response.raise_for_status()
        data = response.json()
        if cfg.provider == "anthropic":
            if data["stop_reason"] != "end_turn":
                raise ValueError("Incomplete review")
            content = "".join(
                row["text"] for row in data["content"] if row["type"] == "text"
            )
        else:
            choice = data["choices"][0]
            if choice["finish_reason"] != "stop":
                raise ValueError("Incomplete review")
            content = choice["message"]["content"]
        review = Review.model_validate_json(content)
        return review, hashlib.sha256(response.content).hexdigest()
    except httpx.HTTPStatusError as exc:
        raise RuntimeError(
            f"Frontier QA returned HTTP {exc.response.status_code}"
        ) from None
    except (httpx.HTTPError, KeyError, IndexError, ValueError, TypeError):
        raise RuntimeError(
            "Frontier QA failed or returned an incomplete review"
        ) from None


def _write_json(path: Path, value: dict[str, Any]) -> None:
    encoded = json.dumps(value, indent=2, allow_nan=False)
    with NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as f:
        temp = Path(f.name)
        f.write(encoded)
    try:
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def complete_frontier_review(
    feedpak: Path,
    work_dir: Path,
    *,
    provider: str | None = None,
    session_review: Path | None = None,
) -> dict[str, Any]:
    """Verify one response against a FeedPak and update only a matching report."""
    if (provider is None) == (session_review is None):
        raise ValueError("Choose one API provider or one session review")
    digest = file_digest(feedpak)
    report_path = work_dir / "chart_report.json"
    original = report_path.read_bytes() if report_path.exists() else None
    report = json.loads(original) if original is not None else {}
    status = report.get("qa_completion", {})
    if original is not None and (
        status.get("feedpak_sha256") != digest
        or status.get("mode") not in {"frontier", "both"}
    ):
        raise ValueError("Chart report does not request review of this FeedPak digest")
    with ZipFile(feedpak) as archive:
        validate_package(archive)
        parts = _tab(archive)
    evidence: dict[str, Any] = {}
    if session_review is not None:
        session = SessionReview.model_validate_json(session_review.read_bytes())
        if session.feedpak_sha256 != digest:
            raise ValueError("Session review does not match this FeedPak digest")
        review: Review = session
        evidence.update(provider="session", reviewer=session.reviewer)
    else:
        cfg = resolve_frontier_qa_config(provider or "auto")
        if cfg is None:
            raise RuntimeError(
                "No configured Frontier API key. Review remains pending. Use "
                "--frontier-provider session for an in-session review."
            )
        attribution = report.get("lead_rhythm_separation", {}).get("attribution", {})
        fields = ("t", "pitch", "guitar", "fused", "piano", "other", "vocals")
        flags = [
            [float(row[k]) if k in row else None for k in fields]
            for row in attribution.get("events", [])
        ]
        payload = json.dumps(
            {"parts": parts, "attribution": flags},
            allow_nan=False,
            separators=(",", ":"),
        )
        if len(payload) > 240000:
            raise ValueError("Review payload too large. Use an in-session review")
        review, response_hash = _submit(cfg, payload)
        evidence.update(
            provider=cfg.provider,
            model=cfg.model,
            payload_sha256=hashlib.sha256(payload.encode()).hexdigest(),
            response_sha256=response_hash,
        )
    for finding in review.findings:
        rows = parts.get(finding.role)
        if not rows or finding.time > max(row[0] + row[3] for row in rows) + 1:
            raise ValueError("Review finding is outside the supplied arrangement")
    if file_digest(feedpak) != digest or (
        original is not None and report_path.read_bytes() != original
    ):
        raise ValueError("Chart changed during review")
    receipt = {
        **evidence,
        "feedpak_sha256": digest,
        "reviewed_at": datetime.now(timezone.utc).isoformat(),
        "external_api_called": provider is not None,
        "review": review.model_dump(exclude={"reviewer", "feedpak_sha256"}),
        "parts": {role: len(rows) for role, rows in parts.items()},
        "in_game_verified": False,
    }
    work_dir.mkdir(parents=True, exist_ok=True)
    receipt_path = work_dir / f"frontier-{digest[:16]}-{evidence['provider']}.json"
    _write_json(receipt_path, receipt)
    if original is not None:
        complete = status["mode"] == "frontier"
        status.update(
            frontier="reviewed",
            completed=complete,
            status="reviewed" if complete else "local_unverified",
            review_receipt=str(receipt_path),
            review_receipt_sha256=file_digest(receipt_path),
            verdict=review.verdict,
        )
        _write_json(report_path, report)
    return receipt


def main(argv: list[str] | None = None) -> None:
    """Complete a pending review without running transcription again."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("feedpak", type=Path)
    parser.add_argument("--work-dir", required=True, type=Path)
    parser.add_argument(
        "--sync-feedback",
        action="store_true",
        help="Publish only a completed playtest review to the local library",
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--provider", choices=FRONTIER_PROVIDERS)
    mode.add_argument("--session-review", type=Path)
    args = parser.parse_args(argv)
    receipt = complete_frontier_review(
        args.feedpak,
        args.work_dir,
        provider=args.provider,
        session_review=args.session_review,
    )
    if args.sync_feedback:
        from src.packaging.publication import deliver_reviewed_chart

        deliver_reviewed_chart(args.feedpak, args.work_dir)
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
