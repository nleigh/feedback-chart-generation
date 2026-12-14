# Make your first chart

Start from the root of a fresh checkout. The demo generates its own 18-second
guitar WAV and an editable FeedPak. You can try Studio on a CPU, or run the
charting pipeline with a CUDA GPU and a public Stage-1 checkpoint.

## Generate and validate the demo

Install [uv](getting-started.md#downloads), then run these commands on Windows
or Linux.

```bash
uv sync --locked --no-dev --python 3.11.15
uv run --no-sync feedback-chart-generation demo
uv run --no-sync feedback-chart-generation validate output/demo/demo.feedpak
```

Expect `[VALID]` and two files under `output/demo/`. The authored `demo.feedpak`
contains 36 notes and the embedded demo audio. `guitar.wav` is the input for the
charting steps below. To generate another copy, pass `demo --out` with a new
directory.

## Edit and export in Studio on a CPU

Install Node.js and npm from the [setup guide](getting-started.md#downloads).
On Windows use the first setup command. On Linux use the second.

```powershell
uv sync --locked --python 3.11.15 --extra runtime --no-install-package tensorflow-io-gcs-filesystem
```

```bash
uv sync --locked --python 3.11.15 --extra runtime
```

```bash
npm --prefix gui ci
npm --prefix gui run build
uv run --no-sync feedback-chart-generation studio --no-open
```

Open `http://127.0.0.1:8000`, select **Chart Studio**, and open **First Guitar
Chart**. Play the guitar stem, select any note, and use **Validate & Export
.feedpak** to save the chart or download its MusicXML. The CPU editor uses the
runtime profile. Audio upload and transcription use the ML profile.
[Editing controls](../gui/README.md#edit-and-export-a-chart)

## Transcribe the demo WAV with a public checkpoint

Install FFmpeg and FFprobe from the [setup guide](getting-started.md#downloads).
On Windows use the first command below. On Linux use the second.

```powershell
uv sync --locked --python 3.11.15 --extra ml --no-install-package tensorflow-io-gcs-filesystem
```

```bash
uv sync --locked --python 3.11.15 --extra ml
```

Create `scratch/first-chart`, then save the published MAESTRO checkpoint as
`scratch/first-chart/kong.pth`. These commands run in PowerShell. On Linux use
`mkdir -p scratch/first-chart` and `curl` in place of the first two commands.
[Checkpoint release](https://zenodo.org/records/10610212)

```powershell
New-Item -ItemType Directory -Force scratch/first-chart | Out-Null
curl.exe --fail --location --retry 3 --output scratch/first-chart/kong.pth 'https://zenodo.org/records/10610212/files/high_resolution_MAESTRO_augmentations.pth?download=1'
```

```bash
uv run --no-sync feedback-chart-generation doctor --preset fast --pipeline-config configs/first_chart.yaml --stage1-ckpt scratch/first-chart/kong.pth --stage1-sha256 b20f72053abc15b78f689b2a8b04c0a06529c8466e898b915803a1daa2011b9e --require-cuda
uv run --no-sync feedback-chart-generation chart output/demo/guitar.wav --preset fast --pipeline-config configs/first_chart.yaml --stage1-ckpt scratch/first-chart/kong.pth --qa-mode none --looper off --force-tuning e_standard --no-notation --work-dir scratch/first-chart/run --output-dir output/first-chart
```

Proceed once `doctor` reports `ready: true` and confirms the SHA-256. The chart
report prints the generated FeedPak path under `output/first-chart` and the
MusicXML path in the work directory. Validate the FeedPak with
`feedback-chart-generation validate` and open it in Studio to compare its detected
notes with the authored demo. For CPU transcription on Windows or Linux, use
the [CPU test stack](../CONTRIBUTING.md#full-verification-before-committing) and omit
`--require-cuda` from the preflight.

This configuration is for isolated guitar. It uses Kong pitch detection,
Viterbi fingering, and DSP techniques. The checkpoint was trained on piano and
the demo uses synthetic audio. For a real mix or the specialist defaults, see
the model provisioning guide. To fine-tune and test a new checkpoint, follow
the GuitarSet walkthrough and pass its checkpoint to `chart --stage1-ckpt`.
[Model setup](getting-started.md#model-downloads-and-verification) ·
[GuitarSet training](guitarset-walkthrough.md)
