"""Tests for release evidence verification and governance metadata."""

from __future__ import annotations

from pathlib import Path


class TestReleaseGovernance:
    """Validate repository governance files and release verification tools."""

    def test_security_policy_and_codeowners_exist(self) -> None:
        sec = Path("SECURITY.md")
        co = Path(".github/CODEOWNERS")

        assert sec.is_file()
        assert co.is_file()
        assert "@nleigh" in co.read_text(encoding="utf-8")
        assert "Reporting a Vulnerability" in sec.read_text(encoding="utf-8")
