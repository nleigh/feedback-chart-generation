"""Contract tests for the read-only release comparison."""

from __future__ import annotations

from pathlib import Path

from scripts.compare_shared import changes, read_tree


def test_both_directions_and_private_names() -> None:
    """Only shared names appear, including deletions and concurrent edits."""
    old = {"a": b"1", "b": b"1", "c": b"1", "d": b"1", "e": b"1", "f": b"1"}
    public = {**old, "a": b"2", "c": b"2", "d": b"3"}
    upstream = {**old, "b": b"2", "c": b"3", "d": b"3", "secret": b"1", "e": b"prior"}
    del upstream["f"]
    assert changes(old, public, {**old, "e": b"prior"}, upstream) == {
        "public": ["a"],
        "source": ["b", "f"],
        "both": ["c"],
        "converged": ["d"],
    }


def test_same_committed_tree_is_quiet() -> None:
    """Verify comparison uses Git objects independently of working-tree edits."""
    tree = read_tree(Path(__file__).resolve().parents[2], "HEAD")
    assert "README.md" in tree
    assert not any(changes(tree, tree, tree, tree).values())
