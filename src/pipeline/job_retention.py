"""Plan or archive old terminal job metadata during offline maintenance."""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from src.packaging.publication import publish_new

from src.pipeline.job_store import JobStore
from src.models.job import JobStatus, JobState


def archive_history(
    store: JobStore, *, days: int, keep: int, apply: bool = False
) -> list[str]:
    """Move only settled records into a restorable archive while the API is stopped."""
    if days < 1 or keep < 1:
        raise ValueError("Require positive age and per-owner minimum")
    cutoff = datetime.now(timezone.utc) - timedelta(days=days)
    states = store.list()
    if store.unreadable:
        raise ValueError("Repair unreadable records before archiving")
    seen: dict[str, int] = {}
    planned = []
    for state in states:
        if (
            state.status
            not in {JobStatus.COMPLETED, JobStatus.CANCELLED, JobStatus.FAILED}
            or state.cleanup_required
        ):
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
    args = parser.parse_args()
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
