"""Verify storage retention at native ownership failure boundaries."""

from __future__ import annotations

import asyncio
from pathlib import Path
import shutil

import pytest

from src.orchestration.owned_directory import cleanup_is_uncertain, owned_directory
from src.orchestration.windows_command import CommandCleanupIncomplete


class TestOwnedDirectory:
    """Retain uncertain work and clean resolved success/failure/cancellation."""

    @pytest.mark.parametrize("ending", ["success", "error", "cancel"])
    def test_resolved_work_is_removed(self, ending):
        root = None
        try:
            with owned_directory() as directory:
                root = Path(directory)
                (root / "data").write_text("fixture")
                if ending == "error":
                    raise ValueError("ordinary failure")
                if ending == "cancel":
                    raise asyncio.CancelledError
        except (ValueError, asyncio.CancelledError):
            pass
        assert root is not None and not root.exists()

    @pytest.mark.parametrize("wrapper", ["direct", "cause", "context", "group"])
    def test_uncertain_storage_survives_wrapping(self, wrapper):
        root = None
        try:
            with pytest.raises(Exception) as result:
                with owned_directory() as directory:
                    root = Path(directory)
                    (root / "data").write_text("owned")
                    try:
                        raise CommandCleanupIncomplete("uncertain fixture")
                    except CommandCleanupIncomplete as error:
                        if wrapper == "cause":
                            raise RuntimeError("export failed") from error
                        if wrapper == "context":
                            raise RuntimeError("export failed") from None
                        if wrapper == "group":
                            raise ExceptionGroup("workers", [error])
                        raise
            assert root is not None and (root / "data").read_text() == "owned"
            assert str(root) in result.value.__notes__[0]
        finally:
            if root is not None and root.exists():
                shutil.rmtree(root)

    def test_cyclic_exception_chain_terminates(self):
        error = RuntimeError("ordinary")
        error.__cause__ = error
        assert not cleanup_is_uncertain(error)

    def test_unresolved_owner_holds_new_outer_staging(self, monkeypatch):
        from src.orchestration import windows_command

        monkeypatch.setattr(
            windows_command, "_failed_owners", [(object(), Path("fixture"))]
        )
        with pytest.raises(CommandCleanupIncomplete, match="admission is held"):
            with owned_directory():
                pytest.fail("new work was admitted")
