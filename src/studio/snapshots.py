"""Check browser-held Studio snapshots without editing or exporting a chart."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from src.studio.chart_studio import _validated_export_notes, load_studio_chart
from src.studio.pulse import PulseChoice


class DraftSnapshot(BaseModel):
    """A single saved draft of an identified arrangement and recording."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, strict=True)
    version: Literal[1]
    arrangement_id: str = Field(min_length=1, max_length=128)
    source_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    open_midi: list[int] = Field(min_length=4, max_length=6)
    capo: int = Field(ge=0, le=12)
    notes: list[dict[str, Any]]
    pulse_choice: PulseChoice | None = None


def validate_snapshot(
    chart_id: str, snapshot: DraftSnapshot, roots: list[Path]
) -> dict[str, Any]:
    """Check the current source, tuning and note positions before restoration."""
    chart = load_studio_chart(chart_id, roots, arrangement_id=snapshot.arrangement_id)
    if chart["source_sha256"] != snapshot.source_sha256:
        raise ValueError("Source chart changed. Open the original version.")
    if chart["capo"] != snapshot.capo or chart["open_midi"] != snapshot.open_midi:
        raise ValueError("The tuning or capo no longer matches this snapshot.")
    if snapshot.pulse_choice and snapshot.pulse_choice not in chart["pulse"].get(
        "choices", {}
    ):
        raise ValueError("This beat grid is unavailable for the selected part.")
    try:
        normalized = _validated_export_notes(snapshot.notes, snapshot.open_midi)
    except (KeyError, TypeError, OverflowError, IndexError, AttributeError) as exc:
        raise ValueError("Malformed snapshot notes") from exc
    if normalized != snapshot.notes:
        raise ValueError("Snapshot notes differ from the expected tuning or notation.")
    return {"validated": True, "note_count": len(normalized)}
