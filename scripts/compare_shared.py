"""List changes to shared files since a paired release, without copying source."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess

Tree = dict[str, bytes]


def read_tree(repo: Path, ref: str) -> Tree:
    """Read only tracked names, modes and Git object identities at a commit."""
    env = {
        k: v
        for k, v in os.environ.items()
        if k
        not in {
            "GIT_DIR",
            "GIT_WORK_TREE",
            "GIT_INDEX_FILE",
            "GIT_COMMON_DIR",
            "GIT_OBJECT_DIRECTORY",
        }
    }

    def git(*args: str) -> bytes:
        return subprocess.check_output(["git", "-C", str(repo), *args], env=env)

    commit = (
        git("rev-parse", "--verify", "--end-of-options", ref + "^{commit}")
        .decode()
        .strip()
    )
    tree = {}
    for record in git("ls-tree", "-rz", commit).split(b"\0"):
        if record:
            identity, path = record.split(b"\t", 1)
            tree[path.decode("utf8", "surrogateescape")] = identity
    return tree


def changes(
    public_base: Tree, public: Tree, source_base: Tree, source: Tree
) -> dict[str, list[str]]:
    """Report only public names and preserve intentional historical differences."""
    result: dict[str, list[str]] = {
        "source": [],
        "public": [],
        "both": [],
        "converged": [],
    }
    shared = (public_base.keys() | public.keys()) & (source_base.keys() | source.keys())
    for name in sorted(shared):
        left = public_base.get(name) != public.get(name)
        right = source_base.get(name) != source.get(name)
        if not (left or right):
            continue
        if public.get(name) == source.get(name):
            group = "converged"
        elif left and right:
            group = "both"
        else:
            group = "public" if left else "source"
        result[group].append(name)
    return result


def main() -> int:
    """Compare two committed snapshots on each side of a previous release."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--source-base", required=True)
    parser.add_argument("--public-base", required=True)
    parser.add_argument("--source-ref", default="HEAD")
    parser.add_argument("--public-ref", default="HEAD")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    here = Path(__file__).resolve().parents[1]
    report = changes(
        read_tree(here, args.public_base),
        read_tree(here, args.public_ref),
        read_tree(args.source, args.source_base),
        read_tree(args.source, args.source_ref),
    )
    print(json.dumps(report, indent=2))
    return int(args.check and any(report[k] for k in ("source", "public", "both")))


if __name__ == "__main__":
    raise SystemExit(main())
