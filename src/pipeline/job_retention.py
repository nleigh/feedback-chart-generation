"""Plan or archive old terminal job metadata during offline maintenance."""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import re
from src.utils.hashing import file_sha256
from src.packaging.publication import publish_new

from src.pipeline.job_store import JobReceiptError, JobStore, _read_receipt, settled
from src.models.job import JobState


def quarantine_receipt(
    store: JobStore, name: str, *, undo: bool = False, apply: bool = False
) -> dict[str, str]:
    """Move one unreadable receipt offline or return its exact bytes for repair."""
    if not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*\.json", name):
        raise ValueError("Expected a receipt filename")
    live = store.root / name
    entries = store.quarantine_entries()
    if undo:
        if live not in entries:
            raise ValueError("Unknown quarantined receipt")
        source = entries[live]
        digest = source.name.partition(".")[0]
        target = live
    else:
        if live in entries:
            raise ValueError("Receipt already quarantined")
        source = live
        if source.is_symlink() or not source.is_file() or source.resolve() != source:
            raise ValueError("Expected a regular live receipt")
        digest = file_sha256(source)
        target = store.root / "quarantine" / f"{digest}.{name}"
    if target.exists() or target.is_symlink():
        raise ValueError("Receipt destination already exists")
    if source.stat().st_nlink != 1 or file_sha256(source) != digest:
        raise ValueError("Receipt changed or linked")
    if not undo:
        try:
            _read_receipt(source)
        except JobReceiptError:
            pass
        else:
            raise ValueError("Cannot quarantine a readable receipt")
    if apply:
        target.parent.mkdir(exist_ok=True)
        if (
            target.parent.resolve() != target.parent
            or source.resolve() != source
            or file_sha256(source) != digest
        ):
            raise ValueError("Receipt changed during quarantine operation")
        store.invalidate_history()
        publish_new(source, target)
        source.unlink(missing_ok=True)
    return dict(name=name, sha256=digest, action="undo" if undo else "quarantine")


def archive_history(
    store: JobStore, *, days: int, keep: int, apply: bool = False
) -> list[str]:
    """Move only settled records into a restorable archive while the API is stopped."""
    if days < 1 or keep < 1:
        raise ValueError("Require positive age and per-owner minimum")
    cutoff = datetime.now(timezone.utc) - timedelta(days=days)
    states = store.list()
    if store.unreadable or store.quarantined:
        raise ValueError("Repair unreadable records before archiving")
    seen: dict[str, int] = {}
    planned = []
    for state in states:
        if not settled(state):
            continue
        seen[state.owner_id] = seen.get(state.owner_id, 0) + 1
        if seen[state.owner_id] <= keep or state.updated_at >= cutoff:
            continue
        source = store.root / f"{state.job_id}.json"
        target = store.root / "archive" / source.name
        if (
            source.is_symlink()
            or target.parent.is_symlink()
            or target.exists()
            or JobState.model_validate_json(source.read_bytes()) != state
        ):
            raise ValueError("History changed or archive already exists")
        planned.append((source, target))
    if apply:
        store.invalidate_history()
        for source, target in planned:
            target.parent.mkdir(exist_ok=True)
            publish_new(source, target)
            source.unlink(missing_ok=True)
    return [src.stem for src, _ in planned]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--older-than-days", type=int, default=90)
    parser.add_argument("--keep-per-owner", type=int, default=100)
    parser.add_argument("--apply-offline", action="store_true")
    repair = parser.add_mutually_exclusive_group()
    repair.add_argument("--quarantine", metavar="NAME")
    repair.add_argument("--undo-quarantine", metavar="NAME")
    args = parser.parse_args()
    if args.quarantine is not None or args.undo_quarantine is not None:
        if not args.root.is_dir():
            parser.error("Require an existing job root")
        result = quarantine_receipt(
            JobStore(args.root),
            args.quarantine if args.quarantine is not None else args.undo_quarantine,
            undo=args.undo_quarantine is not None,
            apply=args.apply_offline,
        )
        print(json.dumps(result))
        raise SystemExit(0)
    print(
        json.dumps(
            archive_history(
                JobStore(args.root),
                days=args.older_than_days,
                keep=args.keep_per_owner,
                apply=args.apply_offline,
            )
        )
    )
