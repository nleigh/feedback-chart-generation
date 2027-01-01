"""Verify saved Studio drafts without publishing them."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.studio.chart_studio import discover_studio_charts, load_studio_chart
from src.studio.snapshots import DraftSnapshot, validate_snapshot
from tests.studio.test_chart_studio import _create_sample_feedpak


def test_validate_renamed_draft_and_reject_mismatches(tmp_path: Path) -> None:
    original = _create_sample_feedpak(tmp_path / "before.feedpak", capo=2)
    chart = load_studio_chart(
        discover_studio_charts([tmp_path])[0]["chart_id"], [tmp_path]
    )
    draft = DraftSnapshot(
        version=1,
        arrangement_id=chart["arrangement_id"],
        source_sha256=chart["source_sha256"],
        open_midi=chart["open_midi"],
        capo=chart["capo"],
        notes=chart["notes"][1:],
        pulse_choice="half",
    )
    renamed = original.rename(tmp_path / "after.feedpak")
    before = renamed.read_bytes()
    cid = discover_studio_charts([tmp_path])[0]["chart_id"]
    assert cid != chart["chart_id"]
    assert validate_snapshot(cid, draft, [tmp_path]) == {
        "validated": True,
        "note_count": 8,
    }
    for update, reason in (
        ({"source_sha256": "0" * 64}, "Source chart changed"),
        ({"capo": 1}, "capo"),
        ({"open_midi": [28, 33, 38, 43]}, "tuning"),
        ({"pulse_choice": "bar_12"}, "beat grid"),
        ({"arrangement_id": "missing"}, "arrangement"),
        ({"notes": [dict(draft.notes[0], midi=95)]}, "Snapshot notes"),
        ({"notes": [dict(draft.notes[0], fret=None)]}, "Malformed snapshot"),
        ({"notes": [draft.notes[0], draft.notes[0]]}, "Ambiguous note"),
    ):
        with pytest.raises(ValueError, match=reason):
            validate_snapshot(cid, draft.model_copy(update=update), [tmp_path])
    assert renamed.read_bytes() == before
    assert list(tmp_path.glob("*.feedpak")) == [renamed]
