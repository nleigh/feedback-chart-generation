"""Verify that tracked repository files remain free of out-of-scope proprietary or downloader references."""

from __future__ import annotations

import argparse
from pathlib import Path
import re
import subprocess
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]

EXCLUDED_PATHS: frozenset[str] = frozenset(
    {
        "gui/package-lock.json",
    }
)

_FORBIDDEN_TOKENS: tuple[str, ...] = (
    "ps" + "arc",
    "rock" + "smith",
    "cd" + "lc",
    "rs2" + "dlc",
    "ubi" + "soft",
    "vgm" + "stream",
    "yt_" + "dlp",
    "yt-" + "dlp",
    "you" + "tube",
)

FORBIDDEN_PATTERN = re.compile(
    "|".join(re.escape(tok) for tok in _FORBIDDEN_TOKENS),
    re.IGNORECASE,
)


def scan_text_for_violations(text: str, rel_path: str) -> list[str]:
    """Return human-readable violation lines for any forbidden token in text."""
    violations: list[str] = []
    for line_no, line in enumerate(text.splitlines(), start=1):
        match = FORBIDDEN_PATTERN.search(line)
        if match is not None:
            violations.append(
                f"{rel_path}:{line_no}: forbidden token '{match.group(0)}'"
            )
    return violations


def _list_tracked_files(repo_root: Path) -> list[str]:
    proc = subprocess.run(
        ["git", "ls-files", "-z"],
        cwd=repo_root,
        capture_output=True,
        check=True,
    )
    return [
        entry.decode("utf-8", errors="replace")
        for entry in proc.stdout.split(b"\x00")
        if entry
    ]


def check_public_scope(repo_root: Path = REPO_ROOT) -> list[str]:
    """Scan all Git-tracked text files under repo_root for out-of-scope references."""
    violations: list[str] = []
    for rel_path in _list_tracked_files(repo_root):
        norm = rel_path.replace("\\", "/")
        if norm in EXCLUDED_PATHS:
            continue
        file_path = repo_root / norm
        if not file_path.is_file():
            continue
        try:
            raw = file_path.read_bytes()
        except OSError:
            continue
        if b"\x00" in raw[:8192]:
            continue
        text = raw.decode("utf-8", errors="ignore")
        violations.extend(scan_text_for_violations(text, norm))
    return violations


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for public-scope hygiene verification."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=REPO_ROOT,
        help="Repository root to scan (defaults to current checkout).",
    )
    args = parser.parse_args(argv)
    violations = check_public_scope(args.root.resolve())
    if violations:
        for item in violations[:50]:
            print(item, file=sys.stderr)
        if len(violations) > 50:
            print(
                f"... and {len(violations) - 50} more violations.",
                file=sys.stderr,
            )
        return 1
    print("Public scope check passed: 0 out-of-scope references found.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
