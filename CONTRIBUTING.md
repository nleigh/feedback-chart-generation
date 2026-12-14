# Contributing

Contributions are welcome! Please review [AGENTS.md](AGENTS.md) and [docs/README.md](docs/README.md) before opening a pull request.

## Development Setup

Install [uv and the relevant system tools](docs/getting-started.md#downloads).
From the root of the checkout, these commands run on Windows and Linux. The
setup script selects Python 3.11.15 and applies the Windows dependency exclusion.

### Lightweight checks

```bash
uv run --no-project --python 3.11.15 python scripts/setup_dev.py
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .
uv run --no-sync python -m pytest -o addopts= tests/scripts/test_doctor.py
```

### Full verification before committing

```bash
uv run --no-project --python 3.11.15 python scripts/setup_dev.py --full
uv run --no-sync mypy src
uv run --no-sync python -c "from pathlib import Path; Path('scratch').mkdir(exist_ok=True)"
uv run --no-sync python -m pytest -n 4 --no-cov --basetemp scratch/pytest-dev
uv run --no-sync pre-commit run --all-files
uv run --no-sync python scripts/ci_check.py --full
npm --prefix gui ci
npm --prefix gui run lint
npm --prefix gui test -- --run
npm --prefix gui run build
```

The full script installs the same CPU test dependencies as CI. Use a separate
environment for a CUDA setup if you also run model inference or training. Prefix
commands with `uv run --no-sync` to retain the CPU test dependencies installed
after the locked development environment. [CUDA setup](docs/getting-started.md#dependency-profiles)

## Guidelines

- **No Binary or Copyrighted Assets**: Never commit audio files, proprietary game archives, `.feedpak` outputs, datasets, checkpoints, API keys, or hardcoded personal filesystem paths.
- **Portable Configuration**: Resolve external directories and binaries through `src/config.py` rather than hardcoding machine-specific paths.
- **Evidence-Backed ML Changes**: Mocked or synthetic unit tests verify code contracts only. Changes to transcription defaults or DSP thresholds require reproducible metrics on artist-disjoint real audio splits (see [docs/training.md](docs/training.md)).
