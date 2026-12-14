"""Check that execution and prepared review materials never impersonate QA receipts."""

from __future__ import annotations

import pytest

from src.pipeline.qa_status import describe_qa_completion


class TestQACompletion:
    """Keep skipped, unavailable and unverified review states distinct."""

    @pytest.mark.parametrize(
        "mode,model,audit,local,status",
        [
            ("none", None, [], "not_requested", "skipped"),
            ("local", None, [], "unavailable", "unavailable"),
            (
                "local",
                "local-model",
                [{"windows_reviewed": 2}],
                "performed_unverified",
                "performed_unverified",
            ),
            (
                "both",
                None,
                [{"frontier_escalation": {}}],
                "unavailable",
                "pending_review",
            ),
            (
                "both",
                "local-model",
                [{"windows_reviewed": 2}],
                "performed_unverified",
                "pending_review",
            ),
            ("frontier", None, [], "not_requested", "pending_review"),
        ],
    )
    def test_completion_requires_review_evidence(
        self, mode, model, audit, local, status
    ):
        result = describe_qa_completion(mode, local_model=model, audit=audit)
        assert result["status"] == status
        assert result["local"] == local
        assert result["completed"] is False
        assert result["review_receipt"] is None
