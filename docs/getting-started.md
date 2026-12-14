# Getting Started & Configuration

## Downloads

- Install **uv** for Python and package management. On Windows, run `winget install --id astral-sh.uv --exact`, then reopen PowerShell. [uv installation](https://docs.astral.sh/uv/getting-started/installation/)
- Install **FFmpeg** for audio workflows. On Windows, download a build linked by FFmpeg, extract it, and add its `bin` directory to `PATH`. Check that both `ffmpeg -version` and `ffprobe -version` work. [FFmpeg downloads](https://ffmpeg.org/download.html)
- Install **Node.js with npm** to build Chart Studio. Use Node.js 24 LTS or a maintained Node.js 22 release at or above 22.13. [Node.js downloads](https://nodejs.org/en/download)
- Install a **CUDA 12.8-compatible NVIDIA driver** for CUDA inference. Check it with `nvidia-smi`. uv downloads the project's CUDA PyTorch wheels with the ML extra. [NVIDIA driver downloads](https://www.nvidia.com/en-us/drivers/)

`pyproject.toml` declares the project and its extras using standard Python metadata and setuptools. `uv.lock` pins the resolved environment and CUDA package source. The repository uses uv and has no `poetry.lock` or Poetry-specific setup. `requirements.txt` and `requirements-ml.txt` are convenience entry points for pip that select the `runtime` and `ml` extras.

## Dependency Profiles

`pyproject.toml` separates lightweight package validation from full API and GPU ML stacks:

| Profile | Install Command | Use Case |
|---|---|---|
| **Core (default)** | `uv sync --locked --no-dev` | Minimal FeedPak creation, schema/interval validation (`feedback-chart-generation validate`), and diagnostics (`doctor`). |
| **Runtime** | `uv sync --locked --extra runtime` | FastAPI dependencies and CPU chart editing. Use the [Windows runtime command](first-chart.md#edit-and-export-in-studio-on-a-cpu) when applicable. Upload transcription requires the ML extra. |
| **Development** | `uv run --no-project --python 3.11.15 python scripts/setup_dev.py` | Contributor tools for lightweight checks. Add `--full` for the CPU test stack used by CI. |
| **GPU / ML and tests** | `uv sync --locked --extra dev --extra ml` | Locked CUDA 12.8 PyTorch, Torchaudio, TorchVision, Demucs, WhisperX, training libraries, and test tools. See the Windows command below. |
| **Gemma Training** | `uv sync --locked --extra gemma` | Transformers, PEFT, TRL, and QLoRA dependencies (Linux / WSL2). |

### Windows x64 development and ML setup

From the repository root, use uv to download Python 3.11.15, install into `.venv`, and check the CUDA build. The Windows lock includes `tensorflow-io-gcs-filesystem` through the Basic Pitch dependency chain. That package has no compatible Windows x64 distribution at the locked version, so the Windows command skips it. Use Linux or [WSL2](https://learn.microsoft.com/en-us/windows/wsl/install) if you need that TensorFlow component.

```powershell
uv python install 3.11.15
uv sync --locked --python 3.11.15 --extra dev --extra ml --no-install-package tensorflow-io-gcs-filesystem
uv run --no-sync python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
uv run --no-sync pre-commit install
```

The CUDA wheel is several gigabytes. `torch.cuda.is_available()` reports whether the installed build can see a usable CUDA device. Keep `--no-sync` on commands in this environment so uv uses the dependencies installed by the Windows command above.

The full checks also exercise optional audio metadata, YourMT3+, GP5, and RoFormer code. The versions below install alongside the Windows lock. The Audio Separator version here covers the cached-stem test. Use the checkpoint provider's compatible runtime when running a live separation.

```powershell
uv pip install audio-separator==0.30.2 onnx==1.19.0 torch==2.8.0+cu128 numpy==1.26.4 ml-dtypes==0.2.0 protobuf==4.25.9 mutagen==1.48.1 mt3-infer==0.2.0 PyGuitarPro==0.11
uv run --no-sync mypy src
uv run --no-sync python -c "from pathlib import Path; Path('scratch').mkdir(exist_ok=True)"
uv run --no-sync python -m pytest -n 4 --no-cov --basetemp scratch/pytest-windows
```

Pytest recreates `scratch/pytest-windows` for each run. Keeping this directory inside the checkout gives the distribution test a short path for its temporary Windows console launcher.

## Environment & Model Configuration (`.env`)

Copy `.env.example` to `.env` to customize model paths or API controls. In PowerShell, use `Copy-Item .env.example .env` for a new checkout.

```bash
cp .env.example .env
```

Key environment variables resolved by `src/config.py`:

- `MODELS_DIR` / `RS_MODELS_DIR`: Root directory containing specialist checkpoints (`guitar-separation/`, `tart-finetuned/`, `muscriptor-finetuned/`, `hft-transformer/`, `yourmt3/`). When unset, `src/config.py` probes existing local/container model mounts and falls back to `~/.cache/feedback-chart-generation/models` (or `%LOCALAPPDATA%\feedback-chart-generation\models` on Windows).
- `LLAMA_SERVER_BIN` / `AI_TOOLS_DIR`: Optional path to native `llama-server` for local Phase-B multimodal QA.
- `API_AUTH_REQUIRED`, `API_TOKEN`, `MAX_UPLOAD_MB`, `MAX_ACTIVE_JOBS`: FastAPI security and admission controls.

Verify your local setup at any time without modifying machine state:

```bash
feedback-chart-generation doctor
# or:
python scripts/doctor.py
```

Use `doctor --preset NAME` to check local transcription prerequisites and
return a failing exit status if they are missing. Pass the same
`--pipeline-config` and `--stage1-ckpt` used by `chart`, and add
`--require-cuda` when GPU execution is required. The preflight checks local
files and dependencies before running inference. [First Chart](first-chart.md#transcribe-the-demo-wav-with-a-public-checkpoint)

## Docker Quickstart

The API image includes Studio at `http://localhost:8000/`. Set a generated `API_TOKEN` and a populated `MODELS_DIR` in `.env`. For the legacy TART backend, set `RS_TART_TRIAL` to a patched Linux checkout with `upstream/` and `env/bin/python`. The native backend uses the installed Python runtime and checkpoints. The local API and worker share a writable GPU lock under `/app/data`. Linux process groups provide cancellation and timeout cleanup. Use container resource limits for deployment-level memory and PID ceilings.

With WSL2/Linux NVIDIA GPU passthrough:

```bash
make docker-build
make docker-up
make docker-logs
```

Run the synthetic upload-to-FeedPak check against the running API container:

```bash
docker compose exec api python -m scripts.smoke_docker_chart
```

To qualify native charting on the isolated synthetic guitar signal, use the
following command. It saves the downloaded FeedPak and a checksum receipt under
the shared data mount.

```bash
docker compose exec api python -m scripts.smoke_docker_chart --separator none --corroborator off --out /app/data/qualification
```

Stop containers with `make docker-down`.

## Model downloads and verification

Package validation and Studio editing use existing artifacts and require no checkpoints. To chart audio, obtain the matching checkpoint files from the model provider for your chosen route. The repository ships the inventory and verifier. Download URLs for the fine-tuned checkpoints require a release lock from the model provider.

| Route | Files below `MODELS_DIR` and additional downloads |
| --- | --- |
| TART Stage-1 and AudioFret | `tart-finetuned/stage1/best_stage1_wise.pth` and `tart-finetuned/audiofret/audiofret_wise70.pt`. The native AudioFret tokenizer is in the checkout. |
| Stem separation | BS-Roformer uses `guitar-separation/bs-roformer/BS-Roformer-SW.ckpt` and the matching `audio-separator` runtime provisioned in the charting environment. Demucs is included in the ML extra and fetches its `htdemucs_6s` weights on first use. |
| Role scoring and techniques | `tart-finetuned/lead_rhythm_role.json` and `tart-finetuned/technique_head.json`. |
| MuScriptor LoRA | `muscriptor-finetuned/v3_1200/model.safetensors` and the matching MuScriptor CLI runtime. Used for the LoRA pitch route or corroboration. |
| Optional models | Beat This! and YourMT3+ are listed by `setup-models --profile optional`. YourMT3+ uses the `mt3-infer` Python package. Local QA needs a separate native inference runner and QA model. |

For BS-Roformer, install the checkpoint provider's compatible `audio-separator` build in `.venv` and keep any matching model configuration files with the checkpoint. [Audio Separator installation](https://github.com/nomadkaraoke/python-audio-separator)

For MuScriptor, the worker runs `uvx --torch-backend=cu128 muscriptor` when `uvx` is on `PATH`. To check the CLI on Python 3.11, run `uvx --python 3.11.15 --torch-backend=cu128 muscriptor transcribe --help`. To use a hosted base model, accept its license and authenticate as described by the upstream project. [MuScriptor installation and model access](https://github.com/muscriptor/muscriptor)

For YourMT3+, install the adapter in the existing ML environment with `uv pip install mt3-infer`. The Python GP5 exporter and its round-trip tests use `uv pip install PyGuitarPro`. [MT3-Infer package](https://pypi.org/project/mt3-infer/) · [PyGuitarPro package](https://pypi.org/project/PyGuitarPro/)

Set `MODELS_DIR` in `.env` to the directory where you put the files. Use the inventory to check the paths. If you have a trusted lock, replace `owner/repository` below with the repository named in the lock and run the download and verification commands. The lock must contain version `1`, a Hugging Face repository, its full commit SHA, and the SHA-256 digests for the archived files. The downloader verifies the bytes before publishing them locally.

```bash
uv run --no-sync feedback-chart-generation setup-models --profile all
uv run --no-sync feedback-chart-generation setup-models --profile core --lock model-lock.json --hf-repo owner/repository
uv run --no-sync feedback-chart-generation setup-models --profile core --verify --lock model-lock.json
uv run --no-sync feedback-chart-generation doctor
```
