# Comparing releases and testing a port

Use two separate clones. Keep a local release record outside both repositories with the full commit IDs of the reviewed source and public release. Fetch each repository’s main branch and record both new commit IDs before comparison. Run the following from the public checkout, substituting the previous pair of commits.

```bash
python -I scripts/compare_shared.py --source ../source --source-base SOURCE_COMMIT --public-base PUBLIC_COMMIT --source-ref origin/main --public-ref origin/main --check
```

The comparison reads Git trees. It neither executes code from the reference tree nor writes, stages or publishes changes. It reports only paths present on both sides at some point across the snapshots. Keep reports local. The four lists distinguish changes in the source, public tree, both trees, and changes that now match. Exit code 1 with a report means differences need review. Git errors abort comparison. Without `--check`, differences are informational.

Uncommitted edits, renamed counterparts and source-only additions require a separate local inventory. Review intentional differences even when file names match. Use a fixture to compare the actual behaviour of differently named entry points. A matching digest alone cannot establish musical fidelity.

## Prepare an update

1. Start a clean branch from public main. Review the public changes first, including dependency proposals. Group changes by behaviour and preserve existing public fixes and the package namespace.
2. Inspect each candidate and its imports. Port the smallest complete change with generated fixtures. Never merge a separate repository’s history. Keep personal settings, credentials, proprietary adapters, model files, recordings, lyric text and local reports out of the public tree.
3. Check both sides with identical generated input. Useful boundary cases include 17 beats at 70 BPM, changed audio with preserved file times, a missing part, a broken chord reference, a repeated upload ID and a review for an older package.
4. Keep experimental musical changes opt-in until independent recordings and player feedback establish transfer. Check the mix and isolated parts, then reopen the final package.

## Release checks

Use the project Python environment, a new output directory for each wheel run, and the locked frontend dependencies.

```bash
uv lock --check
python scripts/check_public_scope.py
python -m ruff check .
python -m ruff format --check .
python -m mypy src
python -m pytest -n 4 --no-cov
python -m pre_commit run --all-files
python scripts/ci_check.py --full
python scripts/check_core_distribution.py --output ../wheel-check
npm --prefix gui ci
npm --prefix gui run lint
npm --prefix gui test
npm --prefix gui run build
git diff --cached --check
```

The scope check reads tracked files. Stage only reviewed files and inspect the staged diff, including new files, before running it. Repeat after any fixes. Use the built wheel in a fresh environment for runtime checks. Record exact versions, passed and skipped checks, remaining uncertainties and any choices to defer a change.

After publication, compare the remote main commit with the tested tree and record the new pair outside the public repository. Carry deferred differences in the review record so the next comparison does not hide them. A scheduled read-only comparison can use the same command with both repositories available locally. Keep any privileged checkout and its reports outside public CI.
