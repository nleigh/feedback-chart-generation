from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts import check_holdout_promotion
from scripts.check_holdout_promotion import METRICS, evaluate


def test_holdout_promotion_requires_paired_evidence_and_no_regression() -> None:
    fixture = {"archive_sha256": "fixture"}
    scores = dict.fromkeys(METRICS, 0.75)
    case = {
        **fixture,
        "baseline": scores,
        "candidate": dict(scores),
        "playability": "tie",
    }
    receipt = {
        "baseline_id": "old",
        "candidate_id": "new",
        "independence_receipt": "admission.json",
        "listening_receipt": "listening.json",
        "cases": [case],
    }
    assert evaluate(receipt, [fixture]) == []
    case["candidate"]["sustain_f1"] = 0.5
    assert evaluate(receipt, [fixture])[0].startswith("sustain_f1 regressed")
    assert evaluate(receipt, [{"archive_sha256": "different"}])


def test_cli_uses_explicit_frozen_cohort(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    manifest = tmp_path / "reserved.json"
    receipt = tmp_path / "paired.json"
    identity = {"archive_sha256": "a" * 64}
    scores = dict.fromkeys(METRICS, 0.75)
    receipt.write_text(
        json.dumps(
            {
                "baseline_id": "old",
                "candidate_id": "new",
                "independence_receipt": "admission.json",
                "listening_receipt": "listening.json",
                "cases": [
                    {
                        **identity,
                        "baseline": scores,
                        "candidate": scores,
                        "playability": "tie",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    import hashlib

    paired = json.loads(receipt.read_bytes())
    for key, fields in (
        ("independence_receipt", dict(independent=True, archives=["a" * 64])),
        ("listening_receipt", dict(blind=True, playability={"a" * 64: "tie"})),
    ):
        data = json.dumps(
            dict(baseline_id="old", candidate_id="new", **fields)
        ).encode()
        (tmp_path / paired[key]).write_bytes(data)
        paired[key + "_sha256"] = hashlib.sha256(data).hexdigest()
    receipt.write_text(json.dumps(paired), encoding="utf-8")
    manifest.write_text(json.dumps([identity]), encoding="utf-8")
    args = [str(receipt), "--reserved-identities", str(manifest)]
    with pytest.raises(SystemExit) as exc:
        check_holdout_promotion.main(args)
    assert exc.value.code == 0
    assert json.loads(capsys.readouterr().out)["passed"] is True

    (tmp_path / "listening.json").write_bytes(b"{}")
    with pytest.raises(SystemExit) as exc:
        check_holdout_promotion.main(args)
    assert exc.value.code == 2
    assert "Digest mismatch" in capsys.readouterr().err

    manifest.write_text(json.dumps([identity, identity]), encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        check_holdout_promotion.main(args)
    assert exc.value.code == 2
    assert "duplicate archive digest" in capsys.readouterr().err


def test_cli_explains_missing_reserved_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(check_holdout_promotion, "RESERVED", tmp_path / "absent.json")
    with pytest.raises(SystemExit) as exc:
        check_holdout_promotion.main([str(tmp_path / "paired.json")])
    assert exc.value.code == 2
    assert "Supply the frozen local cohort with --reserved-identities" in (
        capsys.readouterr().err
    )
