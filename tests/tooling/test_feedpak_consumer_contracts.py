"""AST contract checks for FeedPak arrangement consumers."""

from __future__ import annotations

import ast
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

_FLATTEN_CONSUMERS = (
    "src/formatting/gp5_exporter.py",
    "src/studio/chart_studio.py",
    "src/ml/chord_playability.py",
)

_TECHNIQUE_CONSUMERS = (
    "src/formatting/gp5_exporter.py",
    "src/studio/chart_studio.py",
)


def _called_names(tree: ast.AST) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                names.add(node.func.id)
            elif isinstance(node.func, ast.Attribute):
                names.add(node.func.attr)
    return names


def _has_falsy_slide_check(tree: ast.AST) -> bool:
    for node in ast.walk(tree):
        if isinstance(node, ast.If) and isinstance(node.test, ast.Call):
            func = node.test.func
            if (
                isinstance(func, ast.Attribute)
                and func.attr == "get"
                and node.test.args
                and isinstance(node.test.args[0], ast.Constant)
                and node.test.args[0].value == "sl"
            ):
                return True
    return False


def test_feedpak_consumers_use_flatten_chord_notes() -> None:
    """Every FeedPak arrangement consumer must expand packaged chords via flatten_chord_notes."""
    for rel_path in _FLATTEN_CONSUMERS:
        tree = ast.parse((REPO_ROOT / rel_path).read_text(encoding="utf-8"))
        assert "flatten_chord_notes" in _called_names(
            tree
        ), f"{rel_path} must call flatten_chord_notes()"


def test_feedpak_consumers_use_expanded_techniques_without_falsy_slide_guard() -> None:
    """Arrangement decoders must expand compact flags via expanded_techniques and preserve sl=0."""
    for rel_path in _TECHNIQUE_CONSUMERS:
        tree = ast.parse((REPO_ROOT / rel_path).read_text(encoding="utf-8"))
        assert "expanded_techniques" in _called_names(
            tree
        ), f"{rel_path} must call expanded_techniques()"
        assert not _has_falsy_slide_check(
            tree
        ), f"{rel_path} uses falsy `if obj.get('sl'):` which drops open-string slide target 0"
