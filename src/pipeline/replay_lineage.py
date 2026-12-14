from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

from src.models.feedpak_manifest import ModelProvenance

AUXILIARY_SNAPSHOTS = ("piano_notes.json", "lyrics.json")


def _auxiliary_bytes(path: Path) -> bytes | None:
    if not path.is_file():
        return None
    with path.open("rb") as stream:
        raw = stream.read(4 * 1024 * 1024 + 1)
    if len(raw) > 4 * 1024 * 1024:
        raise ValueError("Replay snapshot exceeds 4 MiB")
    return raw


def _auxiliary_digest(path: Path) -> str | None:
    raw = _auxiliary_bytes(path)
    return hashlib.sha256(raw).hexdigest() if raw is not None else None


def _digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def capture_lineage(
    directory: str | Path,
    stems: dict[str, str],
    manifest: str,
    decoder_policy: dict[str, Any],
) -> dict[str, Any]:
    """Bind saved predictions to their original publication attribution."""
    publication = yaml.safe_load(manifest)
    lineage = {
        "version": "replay-prediction-lineage-v2",
        "model_provenance": publication.get("model_provenance"),
        "decoder_policy": copy.deepcopy(decoder_policy),
        "pre_qa_sha256": _digest(Path(directory) / "guitar_notes_pre_qa.json"),
        "stem_sha256": {name: _digest(Path(path)) for name, path in stems.items()},
        "auxiliary_sha256": {
            name: _auxiliary_digest(Path(directory) / name)
            for name in AUXILIARY_SNAPSHOTS
        },
        "auxiliary_included": {
            name: any(
                arrangement.get("type") == kind
                for arrangement in publication.get("arrangements", [])
            )
            for name, kind in (("piano_notes.json", "piano"), ("lyrics.json", "vocals"))
        },
    }
    for name, included in lineage["auxiliary_included"].items():
        if included and lineage["auxiliary_sha256"][name] is None:
            raise ValueError("Included replay auxiliary snapshot is missing")
    return lineage


def validate_lineage(
    directory: str | Path,
    stems: dict[str, str],
    context: dict[str, Any],
) -> dict[str, Any]:
    """Reject replay without matching notes, stems and recorded attribution."""
    if not isinstance(context, dict):
        raise ValueError("Replay context must be an object")
    lineage = context.get("prediction_lineage")
    if not isinstance(lineage, dict) or lineage.get("version") not in (
        "replay-prediction-lineage-v1",
        "replay-prediction-lineage-v2",
    ):
        raise ValueError("Prior job has no supported prediction lineage; re-run it")
    provenance = lineage.get("model_provenance")
    if not isinstance(provenance, list) or not provenance:
        raise ValueError("Replay model_provenance must retain original attribution")
    for record in provenance:
        ModelProvenance.model_validate(record, strict=True)
    policy = lineage.get("decoder_policy")
    if not isinstance(policy, dict) or not policy:
        raise ValueError("Replay decoder policy is missing")
    json.dumps(policy, allow_nan=False)
    if lineage.get("pre_qa_sha256") != _digest(
        Path(directory) / "guitar_notes_pre_qa.json"
    ):
        raise ValueError("Replay pre-QA notes differ from recorded prediction lineage")
    expected_stems = lineage.get("stem_sha256")
    if not isinstance(expected_stems, dict) or set(expected_stems) != set(stems):
        raise ValueError("Replay stem set differs from recorded prediction lineage")
    for name, path in stems.items():
        if expected_stems[name] != _digest(Path(path)):
            raise ValueError("Replay stem contents differ from prediction lineage")
    expected_auxiliary = lineage.get("auxiliary_sha256")
    included = lineage.get("auxiliary_included")
    if lineage["version"] == "replay-prediction-lineage-v1":
        expected_auxiliary = dict.fromkeys(AUXILIARY_SNAPSHOTS)
        included = dict.fromkeys(AUXILIARY_SNAPSHOTS, False)
    if (
        not isinstance(included, dict)
        or set(included) != set(AUXILIARY_SNAPSHOTS)
        or not all(isinstance(value, bool) for value in included.values())
    ):
        raise ValueError("Replay auxiliary inclusion evidence is missing")
    if not isinstance(expected_auxiliary, dict) or set(expected_auxiliary) != set(
        AUXILIARY_SNAPSHOTS
    ):
        raise ValueError("Replay auxiliary snapshot evidence is missing")
    for name, expected in expected_auxiliary.items():
        path = Path(directory) / name
        actual = _auxiliary_digest(path)
        if actual != expected:
            raise ValueError(
                "Replay auxiliary snapshot differs from prediction lineage"
            )
        if included[name] and actual is None:
            raise ValueError("Included replay auxiliary snapshot is missing")
    return copy.deepcopy(lineage)


def load_auxiliary_notes(
    directory: str | Path, name: str, key: str
) -> list[dict[str, Any]] | None:
    """Read a recorded optional note/lyric list without silently dropping errors."""
    if name not in AUXILIARY_SNAPSHOTS:
        raise ValueError("Unsupported replay snapshot")
    path = Path(directory) / name
    raw = _auxiliary_bytes(path)
    if raw is None:
        return None
    data = json.loads(raw)
    notes = data.get(key) if isinstance(data, dict) else data
    if not isinstance(notes, list) or not all(isinstance(note, dict) for note in notes):
        raise ValueError("Replay snapshot must contain a note/lyric list")
    return notes
