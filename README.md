# FeedBack Chart Generation Pipeline

**Experimental developer preview** for editing, generating and exporting guitar and bass charts. Start with the built-in exercise. It runs on CPU with no account, recording, model download or GPU.

## Try it in a fresh checkout

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then run these commands from the repository root on Windows or Linux.

```bash
uv sync --locked --no-dev --python 3.11.15
uv run --no-sync feedback-chart-generation demo
uv run --no-sync feedback-chart-generation validate output/demo/demo.feedpak
```

Expect `[VALID]`. The 36 notes are authored and the audio is synthesised. This checks package generation and validation. To hear the chart and edit the fingering, follow [Studio setup](docs/first-chart.md#edit-and-export-in-studio-on-a-cpu).

| Goal | What you need |
| --- | --- |
| Inspect or validate a FeedPak | The core environment above |
| Edit and export | Runtime dependencies, Node.js and the [Studio build](docs/first-chart.md#edit-and-export-in-studio-on-a-cpu) |
| Transcribe isolated guitar | [First chart](docs/first-chart.md#transcribe-the-demo-wav-with-a-public-checkpoint), FFmpeg, ML dependencies and one separately sourced Stage-1 checkpoint. This baseline uses Viterbi fingering. |
| Chart a mixed recording | Provision separator, TART, AudioFret and other specialist assets listed below. No hosted specialist bundle is supplied. |

Use audio you have permission to process. Check attacks, rests, fingering and timing by ear before sharing a chart. For a local start, leave optional cloud review disabled with `--qa-mode none`.

See [production readiness](docs/production-readiness.md) for tested capabilities, local job limits and open release checks.

> **Scope & Independence Notice**
>
> FeedBack Chart Generation is an independent, open-source project for authorized local audio. Users supply the recordings. The repository excludes proprietary game archive formats, extractors, builders, converters, and media downloaders. Musical quality on unseen recordings remains under qualification. See the [security and rights policy](docs/security-and-rights.md) and [roadmap](ROADMAP.md).

```mermaid
flowchart LR
    Audio["Local audio (WAV, MP3, FLAC, OGG, M4A)"] --> Separation["Stem and role separation"]
    Separation --> Pitch["Pitch detection and fretboard decoding"]
    Pitch --> Refine["Viterbi and technique refinement"]
    Refine --> QA["Optional multimodal QA"]
    QA --> Export["Export"]
    Refine --> Export
    Export --> Standard["FeedPak v2 and MusicXML 4.0"]
    Standard --> Studio["Interactive Chart Studio (.feedpak input)"]
    Studio --> Edited["Edited FeedPak and MusicXML"]
    Refine --> GP5["Guitar Pro 5 (Python exporter)"]
```

## Review a draft

In [Chart Studio](docs/cli-and-studio.md#recovery-and-review), save a named
snapshot before a difficult edit. Select a phrase to preview matching
fingerings in other repeats, audition the matches and apply only the ones
you choose. Check the pulse and bar lines, especially around pickups.
When exporting GP5 or MusicXML, inspect the conversion report for changes
to timing, sustain and techniques. Keep the FeedPak as the editable source.

## Inputs and outputs

| Direction | Format | Where to use it |
| --- | --- | --- |
| Input | Local `.wav`, `.mp3`, `.flac`, `.ogg`, `.m4a` | Studio accepts these uploads. Use WAV in the single-song CLI examples below. Convert files the local decoder cannot read to WAV with FFmpeg. |
| Input | Timestamp tracklist (`.txt`), `.cue` sheet, or embedded chapters | Guide splits for recordings over 10 minutes with `chart-long`. |
| Input | Existing `.feedpak` | Open an arrangement in Studio for editing or use `validate` to check the archive. |
| Output | FeedPak v2 (`.feedpak`) | Validated archive of arrangements, playback audio, and metadata. |
| Output | MusicXML 4.0 (`.musicxml`) | Lead tablature from `chart`, or the edited arrangement downloaded from Studio. |
| Output | Guitar Pro 5 (`.gp5`) | Select `--exporters feedpak,musicxml,gp5` or enable the format in Studio. Requires PyGuitarPro. |
| Output | Separated stems | Intermediate audio in the work directory and selected playback stems in the FeedPak. Available stems depend on the separator and stem mode. |
| Output | `chart_report.json` | Charting evidence and output paths in each song's work directory. `chart-long` also records part status in `long_audio_manifest.json`. |

## Hardware and model profiles

Run commands from a repository checkout with Python 3.11 and `uv`. Install FFmpeg and FFprobe for audio workflows, and Node.js with npm for Studio. CUDA charting uses the locked CUDA 13.0 wheels. The setup guide lists the downloads and the exact native Windows command for the ML and test environment. [Downloads and Windows setup](docs/getting-started.md#downloads)

| Hardware | Install | Checkpoint profile and starting point |
| --- | --- | --- |
| Core validator only | `uv sync --locked --no-dev` | No checkpoints. Validate existing packages or plan long-audio splits with FFmpeg and FFprobe. |
| CPU or Apple Silicon MPS | Core command above for validation and split planning | No checkpoints for core workflows. Individual stages may support CPU or MPS. The locked `ml` extra targets CUDA and the full specialist workflow on these devices is unqualified. |
| 8–12 GB NVIDIA GPU | `uv sync --locked --extra ml` | Inspect `setup-models --profile core`. Start with short songs, `--corroborator off`, and `--qa-mode none`. Lower free VRAM can still limit individual models. |
| 16 GB NVIDIA GPU | `uv sync --locked --extra ml` | Inspect `setup-models --profile core` for the default specialist stack and `--profile optional` for the alternate corroborator or beat tracker. |
| 24 GB+ NVIDIA GPU | `uv sync --locked --extra ml` | Inspect `setup-models --profile all`. Optional local QA needs separately provisioned models and a native server. Run it in a separate GPU phase from transcription. |

These are starting points. The [device helper](src/utils/device.py) uses **free** CUDA memory for its recommendations, with medium starting at 7.5 GiB and high at 16 GiB.

### Model prerequisites

**For a first chart**, the [first-chart walkthrough](docs/first-chart.md) shows
how to validate or edit a synthetic FeedPak without weights, or transcribe an
isolated guitar WAV with one publicly downloadable Stage-1 checkpoint.

**For the full specialist preset**, read the [third-party notices](THIRD_PARTY_NOTICES.md) first. The optional legacy backend and training integrations require separately authorised external tools. For native inference, install the CUDA ML environment above and
budget **about 3.62 GB (3.37 GiB)** of disk space for the core weights. Set
`MODELS_DIR` in `.env` to the directory containing these files.

| Component | Files below `MODELS_DIR` | Approximate size | Additional prerequisite |
| --- | --- | ---: | --- |
| BS-Roformer-SW stem separator | `guitar-separation/bs-roformer/BS-Roformer-SW.ckpt` and matching `BS-Roformer-SW.yaml` | 667 MiB | Compatible `audio-separator` installation and the matching checkpoint and config from the provider. |
| Fine-tuned Kong pitch detector | `tart-finetuned/stage1/best_stage1_wise.pth` | 94.2 MiB | Fine-tuned guitar weights for the specialist preset. |
| AudioFret string/fret decoder | `tart-finetuned/audiofret/audiofret_wise70.pt` | 77.3 MiB | WiSE-FT α=0.70 weights. Native inference generates the shared vocabulary locally. No upstream checkout is required. |
| MuScriptor-Large corroborator | `muscriptor-finetuned/v3_1200/model.safetensors` and matching `config.json` | 2.55 GiB | Merged v3_1200 weights and the MuScriptor CLI. Upstream base weights are gated under CC BY-NC 4.0 and additional terms. [Upstream model card](https://huggingface.co/MuScriptor/muscriptor-large) |
| Lead/rhythm classifier and technique head | `tart-finetuned/lead_rhythm_role.json` and `tart-finetuned/technique_head.json` | 16 KiB combined | Matching JSON weights. |

The [checkpoint publication milestone](ROADMAP.md#remaining-milestones-external--hardware--human-gated)
is still open. Its ~211 MiB estimate is consistent with a bundle containing
the fine-tuned guitar weights and the 39 MiB MuScriptor adapter. The current
specialist route loads the larger merged model.
Obtain the specialist weights and companion configs separately unless a release
provider supplies a complete bundle and trusted lock.

```bash
uv run --no-sync feedback-chart-generation setup-models --profile core
uv run --no-sync feedback-chart-generation doctor --preset default --require-cuda
```

`setup-models` inventories the core weights. Its download mode requires a trusted
lock with one pinned Hugging Face repository revision and SHA-256 hashes for
all six core entries. Companion configs and backend runtimes are provisioned
separately. Beat This! and YourMT3+ are optional and add about 643 MB combined.
Local QA has separate model and runtime requirements.
[Provisioning instructions](docs/getting-started.md#model-downloads-and-verification)

## Quickstart

Start with the [first-chart walkthrough](docs/first-chart.md). Generate and
validate a synthetic FeedPak, edit it in Studio on a CPU, or transcribe the
same audio using a downloadable Stage-1 checkpoint.

### Single-song and long-audio charting

After installing and provisioning the CUDA profile, replace the example files with authorized recordings. Use `chart` for songs up to 10 minutes. For longer recordings, inspect the proposed splits before running the batch. Add `--timestamps "path/to/tracks.cue"` to both long-audio commands to use a supplied cue sheet.

```bash
uv run --no-sync feedback-chart-generation chart "path/to/song.wav" --title "Song" --artist "Artist" --qa-mode none
uv run --no-sync feedback-chart-generation chart-long "path/to/live-set.mp3" --title "Live Set" --artist "Artist" --plan-only
uv run --no-sync feedback-chart-generation chart-long "path/to/live-set.mp3" --title "Live Set" --artist "Artist" --qa-mode none
```

Validate a generated package in either the core or ML environment.

```bash
uv run --no-sync feedback-chart-generation validate "path/to/chart.feedpak"
```

### Interactive web Chart Studio

Install the runtime extra to edit existing packages, or the ML extra and
specialist models to transcribe uploads. Use the
[platform-specific setup command](docs/first-chart.md#edit-and-export-in-studio-on-a-cpu),
then build the frontend and open `http://127.0.0.1:8000`.

```bash
npm --prefix gui ci
npm --prefix gui run build
uv run --no-sync feedback-chart-generation studio --port 8000
```

With GNU Make, run `make gui-build` followed by `make run-gui` for the same single-port setup. The [Chart Studio guide](gui/README.md) covers editing, API authentication, and the two-server Vite development workflow.

### Swapping models and separators

Try another separator or corroborator without changing the application.

```bash
uv run --no-sync feedback-chart-generation list-models --json
uv run --no-sync feedback-chart-generation chart "path/to/song.wav" --title "Song" --artist "Artist" --separator demucs --stage1-backend tart --corroborator off --qa-mode none
```

| Option | Values |
| --- | --- |
| `--separator` | `auto`, `roformer`, `demucs`, [`stem_fission`](docs/stem-fission.md), `none` |
| `--stage1-backend` | `tart`, `kong_stage1`, `muscriptor_lora`, `guitar_tab_crnn` |
| `--stage1-ckpt` | Explicit Stage-1 checkpoint for Kong or TART |
| `--preset` | `default`, `fast`, `low_vram`, `full_band` |
| `--exporters` | Comma-separated format IDs such as `feedpak,musicxml,gp5` |
| `--corroborator` | `auto`, `muscriptor`, `yourmt3`, `off` |
| `--qa-mode` | `none`, `local`, `frontier`, `both` |

Frontier mode prepares a review packet for the current session by default. Use the [Frontier chart review skill](skills/frontier-chart-review/SKILL.md) to compare the recording with the final tab, then [record the review](docs/frontier-review.md). External submission requires an explicit provider. Provision the selected backend before running it. See the [CLI guide](docs/cli-and-studio.md) and [QA model documentation](docs/models-and-qa.md).

### Training on open datasets

The GuitarSet walkthrough covers exact public downloads, one GPU training epoch,
and paired evaluation on held-out recordings. It also explains how to prepare
training annotations from your own verified FeedBack charts. [GuitarSet walkthrough](docs/guitarset-walkthrough.md)

[Dataset preparation and training](docs/training.md) · [Extending models and stages](docs/extending-models-and-stages.md)

## Documentation

- [Documentation index](docs/README.md)
- [Architecture](docs/architecture.md) and [packaging formats](docs/packaging-and-formats.md)
- [Deployment and configuration](docs/getting-started.md)
- [Contributing](CONTRIBUTING.md) and [testing](docs/testing.md)

## ML dependency compatibility

Use Python 3.11.15 and run `uv sync --locked --extra ml` from this checkout.
The scientific stack supports Python 3.11 and 3.12. Use a driver compatible
with CUDA 13.0 for the locked GPU wheels. For CPU tests, run
`python scripts/setup_dev.py --full` in a separate checkout.

The ML extra builds Spotify Basic Pitch 0.4.0 locally for ONNX inference.
The build downloads the [upstream wheel](https://pypi.org/project/basic-pitch/0.4.0/),
checks SHA-256, and retains the inference modules, ONNX graph, Apache 2.0
license and NOTICE. It uses resampy 0.4.3 or newer. This avoids the upstream
TensorFlow and Keras pins. The first install needs network access.
The local variant is available through the checkout's uv sources only.

Audio Separator 0.49.1 requires the ONNX weekly distribution. The lock and
CPU test list select the same build. Installing stable ONNX alongside it
would place two distributions in the same Python namespace. Run
`uv pip check` after changing the CPU environment and run
`uv lock --upgrade --dry-run` to check upgrades across the optional extras.

The optional vLLM launcher runs a separate Linux environment using
`uvx --python 3.11 --from vllm==0.35.0 vllm serve` on loopback. Allow
space for the initial download or configure an existing endpoint with
`VLLM_API_BASE`. The Gemma extra uses Transformers and PEFT. Install
Unsloth or Torch-TensorRT in dedicated environments if needed, as their
release-specific dataset and CUDA constraints can conflict with charting.
