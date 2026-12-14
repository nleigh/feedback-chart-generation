from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from scripts.score_chart_review import score_reviews
from src.ml.vlm_jury_adjudicator import checked_voicing


def _write(path: Path, data: object) -> str:
    path.write_text(json.dumps(data), encoding="utf-8")
    return hashlib.sha256(path.read_bytes()).hexdigest()


class TestChartReviewReceipts:
    def test_voicing_preserves_pitch_and_sustain_and_rejects_collision(self) -> None:
        original = {"t": 1.12548, "d": 0.4, "string": 5, "fret": 0}
        before = dict(original, t=1.1255)
        after = dict(before, string=2, fret=14)
        tuning = [38, 45, 50, 55, 59, 64]
        assert checked_voicing([original], [0], [before], [after], tuning) == [
            dict(original, string=2, fret=14)
        ]
        for invalid in (dict(after, fret=15), dict(after, d=0.39)):
            assert checked_voicing([original], [0], [before], [invalid], tuning) is None
        overlap = {"t": 1.3, "d": 0.2, "string": 2, "fret": 12}
        assert (
            checked_voicing([original, overlap], [0], [before], [after], tuning) is None
        )

    def test_score_same_hashed_evidence_with_coverage(self, tmp_path: Path) -> None:
        reference = tmp_path / "answer.json"
        proof = tmp_path / "pitch.json"
        proof_sha = _write(proof, {"midi": 55})
        reference_sha = _write(
            reference,
            {
                "judgments": [
                    {"id": "case-1", "verdict": "current"},
                    {"id": "case-2", "verdict": "current"},
                ],
            },
        )
        packet = tmp_path / "packet.json"
        case = {
            "task": "vocal_register",
            "window": [1.0, 2.0],
            "evidence": {"pitch": {"path": proof.name, "sha256": proof_sha}},
            "display_map": {"A": "challenger", "B": "current"},
            "approval_verdicts": ["challenger"],
        }
        packet_sha = _write(
            packet,
            {
                "reference_sha256": reference_sha,
                "cases": [dict(case, id="case-1"), dict(case, id="case-2")],
            },
        )
        local = tmp_path / "local.json"
        frontier = tmp_path / "frontier.json"
        for path, route, vote in (
            (local, "local", "A"),
            (frontier, "frontier_chat", "B"),
        ):
            _write(
                path,
                {
                    "packet_sha256": packet_sha,
                    "route": route,
                    "model_id": route,
                    "decisions": [
                        {
                            "id": "case-1",
                            "disposition": "verdict",
                            "verdict": vote,
                            "evidence": ["pitch"],
                        }
                    ],
                },
            )
        result = score_reviews(packet, reference, [local, frontier])
        assert [r["coverage"] for r in result["reviewers"]] == [0.5, 0.5]
        assert [r["accuracy_on_answered"] for r in result["reviewers"]] == [0.0, 1.0]
        assert [r["false_approvals"] for r in result["reviewers"]] == [1, 0]
        _write(proof, {"midi": 67})
        with pytest.raises(ValueError, match="Changed packet asset"):
            score_reviews(packet, reference, [local, frontier])
