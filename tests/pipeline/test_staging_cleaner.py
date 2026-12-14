from __future__ import annotations

from datetime import datetime, timedelta, timezone
import os
from pathlib import Path

from src.pipeline.staging_cleaner import StagingCleaner


class TestStagingCleaner:
    """Tests for abandoned-input cleanup."""

    def test_prunes_only_expired_job_directories(self, tmp_path: Path) -> None:
        expired = tmp_path / "expired"
        recent = tmp_path / "recent"
        expired.mkdir()
        recent.mkdir()
        now = datetime.now(timezone.utc)
        old_timestamp = (now - timedelta(hours=25)).timestamp()
        os.utime(expired, (old_timestamp, old_timestamp))

        removed = StagingCleaner(tmp_path).prune(now)

        assert removed == [expired]
        assert not expired.exists()
        assert recent.exists()

    def test_preserves_browser_ownership_directories_regardless_of_age(self, tmp_path):
        now = datetime.now(timezone.utc)
        old = (now - timedelta(days=30)).timestamp()
        protected = [
            tmp_path / ".browser-job-interrupted",
            tmp_path / ".browser-legacy",
        ]
        ordinary = tmp_path / "expired-job"
        for path in [*protected, ordinary]:
            path.mkdir()
            os.utime(path, (old, old))
        assert StagingCleaner(tmp_path).prune(now) == [ordinary]
        assert all(path.is_dir() for path in protected)
