from __future__ import annotations

from pathlib import Path

import pytest

from scripts.check_holdout_promotion import METRICS, evaluate, verify_evidence
from src.ml.tab_note_utils import sanitize_note_bend_points
from src.packaging.publication import publish_feedpak


def test_first_beat_relative_bend() -> None:
    note = {"t": 0.25, "sus": 1.2, "bnv": [{"t": 0, "v": 0}, {"t": 0.6, "v": 2}]}
    assert sanitize_note_bend_points(note) == [
        {"t": 0.25, "v": 0},
        {"t": 0.85, "v": 2},
    ]


def test_publish_retries_cannot_replace_other_revision(tmp_path: Path) -> None:
    source = tmp_path / "source"
    destination = tmp_path / "installed"
    source.write_bytes(b"first")
    for _ in range(2):
        assert publish_feedpak(source, destination) == destination
    source.write_bytes(b"second")
    with pytest.raises(FileExistsError):
        publish_feedpak(source, destination)
    assert destination.read_bytes() == b"first"


def test_reject_pitch_loss_and_missing_audit(tmp_path: Path) -> None:
    baseline = dict.fromkeys(METRICS, 0.5)
    case = {
        "archive_sha256": "a",
        "baseline": baseline,
        "candidate": dict(baseline, pitch_f1_50ms=0.4),
        "playability": "tie",
    }
    receipt = dict(
        cases=[case],
        baseline_id="b",
        candidate_id="c",
        independence_receipt="audit.json",
        listening_receipt="votes.json",
    )
    assert "pitch_f1" in evaluate(receipt, [case])[0]
    with pytest.raises(FileNotFoundError):
        verify_evidence(receipt, tmp_path)


def test_pickup_and_waltz_survive_gp5(tmp_path: Path) -> None:
    gp = pytest.importorskip("guitarpro")
    from src.formatting.gp5_exporter import export_gp5

    dest = tmp_path / "pickup.gp5"
    notes = [{"t": t, "d": 0.1, "string": 1, "fret": 2} for t in (0.25, 1.25, 2.75)]
    beats = [
        {"time": 1 + i / 2, "measure": 1 + i // 3 if i % 3 == 0 else -1}
        for i in range(7)
    ]
    assert export_gp5(dest, [{"notes": notes}], beats=beats)["notes"] == 3
    assert gp.parse(str(dest)).measureHeaders[1].timeSignature.numerator == 3


@pytest.mark.usefixtures("isolated_recipe_assets")
def test_recipe_detects_replaced_weights(tmp_path: Path) -> None:
    from src.pipeline.chart_long_audio_cli import _recipe_identity

    weights = tmp_path / "checkpoint"
    weights.write_bytes(b"one")
    initial = _recipe_identity((weights,))
    assert initial == _recipe_identity((weights,))
    weights.write_bytes(b"two")
    assert initial != _recipe_identity((weights,))
    weights.unlink()
    with pytest.raises(FileNotFoundError):
        _recipe_identity((weights,))


def test_bind_votes_to_pair(tmp_path: Path) -> None:
    import hashlib
    import json

    ids = dict(baseline_id="old", candidate_id="new")
    receipt = dict(**ids, cases=[dict(archive_sha256="abc", playability="tie")])
    for key, fields in (
        ("independence_receipt", dict(independent=True, archives=["abc"])),
        ("listening_receipt", dict(blind=True, playability={"abc": "tie"})),
    ):
        data = json.dumps(dict(**ids, **fields)).encode()
        (tmp_path / key).write_bytes(data)
        receipt[key] = key
        receipt[key + "_sha256"] = hashlib.sha256(data).hexdigest()
    verify_evidence(receipt, tmp_path)
    receipt["candidate_id"] = "other"
    with pytest.raises(ValueError, match="Unpaired"):
        verify_evidence(receipt, tmp_path)
