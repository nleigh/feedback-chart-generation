# Testing & Quality Gates

## Test Profiles

`pytest.ini` runs unit and contract tests in parallel (`-n 4 --dist=loadscope`) and excludes hardware/corpus-provisioned `@pytest.mark.integration` tests by default.

| Command | Scope |
|---|---|
| `make test` | Parallel unit & contract suite (`pytest -n 4 --no-cov`). |
| `make test-fast` | Quiet parallel unit & contract run (`-q`). |
| `make test-cov` | Parallel unit & contract run with `src/` coverage report. |
| `make test-integration` | Run the integration profile, including the Redis recovery tests (`pytest -m integration -n 0 --no-cov`). |
| `make lint` | `ruff check .` and `ruff format --check .`. |
| `make typecheck` | `mypy src` strict type-checking contract. |
| `make gui-check` | Frontend ESLint, Vitest unit suite, and production Vite bundle build in `gui/`. |
| `make smoke` | FeedPak packaging, public scope and frozen environment checks (`scripts/ci_check.py --full`). |
| `make ci` | Runs `lint`, `typecheck`, `test`, `smoke`, and `gui-check` end-to-end. |

On Windows PowerShell without `make`, run commands directly via `.\.venv\Scripts\python.exe`:

```powershell
.\.venv\Scripts\python.exe -m pytest -n auto --no-cov
.\.venv\Scripts\python.exe -m pre_commit run --all-files
.\.venv\Scripts\python.exe scripts/ci_check.py --full
```

## Optional checks

- Set `FEEDBACK_TEST_REDIS_URL` to a disposable Redis instance before running the integration profile. The tests create temporary queues and exercise worker crashes and cancellation.
- Set `FEEDBACK_TART_TRIAL` to your local trial folder containing `upstream/` and use `USE_TF=0` to exercise the optional fretting and duration tests. The MuScriptor tokenizer and adapter tests need an importable MuScriptor package.
- Follow the [independent playback checks](packaging-and-formats.md#independent-playback-checks) to verify GP5 and MusicXML fixtures with alphaTab.
- Exercise process ownership on both Linux and Windows. Checks that require the other platform are skipped locally.

## Installed Core Wheel Qualification

`.github/workflows/core-distribution.yml` executes `scripts/check_core_distribution.py` + `scripts/qualify_core_install.py` in an isolated virtual environment (`uv sync --locked --no-dev`) to prove that the minimal `feedback-chart-generation` wheel builds, validates `.feedpak` packages, rejects invalid note intervals, and provides clear CLI guidance without importing `torch`, `fastapi`, or `openai`.

## Live concert chart review

- Compare chapter audio against the master at the declared source offsets, including the joins. For a continuous cut, verify the exact kept sample range and locate the interview boundary in the local recording so the finale decay survives.
- Count maximum-difficulty note attacks before the first exported beat. Inspect the mix and drum stem in overlapping windows to tell a missing beat grid from a free-time introduction. Preserve the recorded attacks and held notes when revising beat markers.
- Test suspected keyboard voicings in a short A/B using the isolated stem and synthesized guitar tab. Check whether the low tone is already ringing, whether inner voices have independent attacks, and whether the parts fit under one hand on guitar.

## Conventions

- Mirror `src/<pkg>/<module>.py` in `tests/<pkg>/test_<module>.py`.
- Never commit binary audio (`.wav`, `.mp3`, `.ogg`), `.feedpak` outputs, or model checkpoints to Git; synthesize deterministic audio/ZIP fixtures inside `tmp_path`.
