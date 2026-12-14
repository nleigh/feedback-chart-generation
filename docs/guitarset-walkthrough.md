# Train and evaluate a GuitarSet checkpoint

This PowerShell walkthrough starts from a clean checkout. It fine-tunes the
Kong Stage-1 pitch detector for one epoch, then charts the same held-out
recordings with the public initialization weights and the resulting trained
weights. The evaluation uses Viterbi fingering and DSP technique rules.

## 1. Set up the environment

Use an NVIDIA GPU with at least 8 GiB free for the small batch in this example.
Install `uv`, FFmpeg and FFprobe, and a CUDA 12.8-compatible driver. Run the
commands from the repository root. [Windows setup](getting-started.md#downloads)

```powershell
uv python install 3.11.15
uv sync --locked --python 3.11.15 --extra ml --no-install-package tensorflow-io-gcs-filesystem
uv run --no-sync python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

The final value should be `True`. Close other GPU inference and training jobs
before running the fit. A clean checkout uses the in-repo Kong model and note
decoder for training. The explicit checkpoint below supplies the starting weights.

## 2. Download and verify the inputs

Use `annotation.zip` and `audio_mono-mic.zip` from GuitarSet 1.1.0. Keep both
archives zipped. The starter checkpoint comes from the authors of *A Data-Driven
Analysis of Robust Automatic Piano Transcription*. It uses MAESTRO piano audio
and the matching Kong note model. [GuitarSet release](https://zenodo.org/records/3371780) ·
[MAESTRO checkpoint release](https://zenodo.org/records/10610212)

```powershell
$run = 'scratch/guitarset-walkthrough'
$inputs = "$run/downloads"
$baseline = "$inputs/kong-piano.pth"
New-Item -ItemType Directory -Force $inputs | Out-Null

curl.exe --fail --location --retry 3 --output "$inputs/annotation.zip" 'https://zenodo.org/records/3371780/files/annotation.zip?download=1'
curl.exe --fail --location --retry 3 --output "$inputs/audio_mono-mic.zip" 'https://zenodo.org/records/3371780/files/audio_mono-mic.zip?download=1'
curl.exe --fail --location --retry 3 --output $baseline 'https://zenodo.org/records/10610212/files/high_resolution_MAESTRO_augmentations.pth?download=1'

$expected = @{
    "$inputs/annotation.zip" = '8daa02e6417ccca1685feb44b135e95928ad7037e5032ecb326b5791856fda99'
    "$inputs/audio_mono-mic.zip" = '237cdc58353d25c3c9683f4565a0f1cf2db30a9051abca545a919f8f1296dc28'
    $baseline = 'b20f72053abc15b78f689b2a8b04c0a06529c8466e898b915803a1daa2011b9e'
}
foreach ($path in $expected.Keys) {
    if ((Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash -ne $expected[$path]) {
        throw "Missing or mismatched download: $path"
    }
}
```

## 3. Prepare the corpus

```powershell
uv run --no-sync feedback-chart-generation prepare-corpus "$inputs/annotation.zip" --format guitarset --guitarset-audio "$inputs/audio_mono-mic.zip" --separate none --out "$run/corpus"
$corpus = Get-Content "$run/corpus/corpus_manifest.json" -Raw | ConvertFrom-Json
$corpus | Group-Object split | Select-Object Name, Count
```

Expect 80 train, 20 validation and 20 test recordings. The builder's fixed
partition keeps performers and progressions disjoint. It verifies the
archives and writes aligned WAVs, normalized annotations and a rejection
manifest alongside `corpus_manifest.json`. [Corpus builder](training.md#prepare-a-corpus-train-and-evaluate)

## 4. Run one training epoch

```powershell
$config = 'configs/training/guitarset_kong_pilot.yaml'
uv run --no-sync feedback-chart-generation train stage1 --corpus "$run/corpus" --config $config --vram-tier 8gb --pretrained $baseline --out "$run/train" --dry-run
uv run --no-sync feedback-chart-generation train stage1 --corpus "$run/corpus" --config $config --vram-tier 8gb --pretrained $baseline --out "$run/train"
```

The plan should report batch size 1 and gradient accumulation 4. The fit uses
64 ten-second training windows in FP32+TF32. It saves the final trained weights
under `model` in `last_stage1_state.pth` and writes the validation-selected and
calibrated checkpoint as `best_stage1_wise.pth`. Check `best_source` in
`stage1_training_summary.json` to see whether validation selected a training
epoch or retained the starting weights. Keep the summary and
`training_receipt.json` with the checkpoints.

## 5. Evaluate on the held-out recordings

To measure the effect of one training epoch, compare the final training state
with the starting weights. The evaluator reads the model weights from each
file and uses the same pitch thresholds, fingering decoder, and technique rules
for both runs. GuitarSet already supplies isolated guitar. The local preset
override selects DSP technique rules.

```powershell
@'
separator: none
technique_classifier: dsp_rules
'@ | Set-Content "$run/eval-preset.yaml" -Encoding ascii

uv run --no-sync feedback-chart-generation eval-checkpoint --corpus "$run/corpus" --split test --preset fast --preset-config "$run/eval-preset.yaml" --stage1-ckpt $baseline --out "$run/baseline"
uv run --no-sync feedback-chart-generation eval-checkpoint --corpus "$run/corpus" --split test --preset fast --preset-config "$run/eval-preset.yaml" --stage1-ckpt "$run/train/last_stage1_state.pth" --out "$run/candidate" --compare-baseline "$run/baseline/eval_receipt.json"
```

Each `eval_receipt.json` records the checkpoint digest and scores for all 20
recordings. Read `paired_receipt.json` in the candidate directory for the
matched comparison. Check pitch and onset scores alongside string/fret and
sustain scores. The admitted reference set contains zero bend curves. Keep test
results for reporting and use `--split val` when tuning the model. Shared default
changes require reserved recordings and blind playability review. [Promotion gate](training.md#unseen-recording-promotion-gate)

### Example result

The Windows verification run completed 16 optimizer steps on an RTX 5090.
Validation retained the starting weights and both checkpoints produced valid
FeedPak exports for all 20 test recordings. The final trained weights improved
pitch and sustain scores while onset and string/fret scores declined.

| Macro F1 | Starting weights | After one epoch |
| --- | ---: | ---: |
| Onset at 50 ms | 0.9181 | 0.9142 |
| Pitch at 50 ms | 0.8899 | 0.8958 |
| String and fret at 50 ms | 0.4669 | 0.4662 |
| Sustain | 0.2287 | 0.2710 |

## Use your own verified charts

For a FeedBack `.feedpak` chart, review the arrangement against the original
recording in Chart Studio and use the verified MusicXML export as the annotation.
You can also use hand-authored or verified MusicXML, GP5, JAMS or JSON annotations.
Pair the annotation with its matching audio and follow the local-pairs layout.
[Chart Studio export](../gui/README.md#edit-and-export-a-chart) · [Local corpus layout](training.md#prepare-a-corpus-train-and-evaluate)
