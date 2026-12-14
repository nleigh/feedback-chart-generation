"""Tests for the standalone public-scope hygiene gate."""

from __future__ import annotations

from pathlib import Path

from scripts.check_public_scope import check_public_scope, scan_text_for_violations

REPO_ROOT = Path(__file__).resolve().parents[2]


class TestPublicScopeGuard:
    """Ensure the public repository remains decoupled from out-of-scope formats and downloaders."""

    def test_detects_forbidden_tokens(self) -> None:
        sample = (
            "line ok\n" + ("ps" + "arc") + " archive\n" + ("you" + "tube") + " url\n"
        )
        found = scan_text_for_violations(sample, "example.py")
        assert len(found) == 2
        assert found[0].startswith("example.py:2:")
        assert found[1].startswith("example.py:3:")

    def test_allows_clean_charting_content(self) -> None:
        sample = "FeedPak v2 guitar tablature and MusicXML export from local WAV/MP3."
        assert scan_text_for_violations(sample, "clean.md") == []

    def test_repository_passes_public_scope_check(self) -> None:
        assert check_public_scope(REPO_ROOT) == []
