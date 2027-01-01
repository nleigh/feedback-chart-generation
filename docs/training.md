# Dataset Building & Model Training

Start with the [GuitarSet walkthrough](guitarset-walkthrough.md) for a public
checkpoint, one GPU training epoch, and a paired held-out evaluation.

## Prepare a Corpus, Train and Evaluate

Install the locked Python 3.11.15 ML environment with `uv sync --locked --extra ml`.
For GP5 import, also run `uv pip install PyGuitarPro`. The project uses
`pyproject.toml` and `uv.lock`. [Installation and checkpoint locations](getting-started.md)

- **Your recordings.** Put one WAV, FLAC or MP3 and its matching MusicXML, GP5,
  JAMS or JSON annotations under a directory named for the artist. Use the same
  filename stem for audio and tab. A single audio file can use a sibling
  `annotations.json`. Pass `--artist` for a single artist without embedded
  metadata. JSON string indices run from 0 (lowest) to 5 (highest).
- **GuitarSet 1.1.0.** Download `annotation.zip` and `audio_mono-mic.zip` and
  leave them zipped. The builder verifies the release hashes and uses the existing
  performer and progression partitions. [GuitarSet release](https://zenodo.org/records/3371780)
- **Guitar-TECHS.** Download the desired performer archives. Extract one audio
  capture per take, such as DI, and put it beside its per-string MIDI file
  under the performer directory (P1, P2 or P3). Give the audio and MIDI the same
  filename stem. Confirm tuning from source metadata and pass MIDI open pitches
  low to high using `--open-midi`. The release reports capture offsets up to
  100 ms, so some takes can fail admission. [Guitar-TECHS release](https://zenodo.org/records/14963133)

```powershell
uv run --no-sync feedback-chart-generation prepare-corpus scratch/local-pairs --separate none --out scratch/open-corpus
uv run --no-sync feedback-chart-generation prepare-corpus scratch/downloads/annotation.zip --format guitarset --guitarset-audio scratch/downloads/audio_mono-mic.zip --out scratch/guitarset-corpus
uv run --no-sync feedback-chart-generation prepare-corpus scratch/guitartechs-pairs --format guitartechs --open-midi 40 45 50 55 59 64 --out scratch/guitartechs-corpus
```

Use `--separate auto` for mixes and `--separate none` for isolated guitar.
The builder requires a confident pitch-specific CQT attack match
(`|lag| <= 35 ms`, `z >= 2.2`) and records the lag and any rejection.
`--align` corrects and rechecks confident offsets in local rehearsal recordings.
`--exclude-identities` accepts a JSON array of held-out artists or SHA-256 hashes.
The corpus contains versioned annotations and 16 kHz and 22.05 kHz guitar WAVs.
Local and Guitar-TECHS corpora need at least three artists for separate train,
validation and test splits.

### Try a local WAV and JSON pair

From the repository root, generate a four-second mono WAV and its matching
JSON sidecar, then run the CPU corpus builder. The generator uses only the
Python standard library. The builder uses the ML environment installed above.

```powershell
uv run --no-sync python scripts/make_local_corpus_example.py scratch/local-adapter/aligned
uv run --no-sync feedback-chart-generation prepare-corpus scratch/local-adapter/aligned --format local --separate none --out scratch/local-adapter/aligned-corpus
```

Use the generated `example.json` as a target when adapting verified FeedBack
or other chart annotations and matching guitar audio. This excerpt shows one
note from each part. The generator writes all six lead notes needed for the demo.

```json
{
  "artist": "Synthetic Guitar",
  "title": "Local corpus example",
  "effective_open_midi": [42, 47, 52, 57, 61, 66],
  "capo": 2,
  "lead_notes": [{"start": 0.5, "duration": 0.28, "string": 5, "fret": 4}],
  "rhythm_only_notes": [{"start": 0.15, "duration": 0.18, "string": 0, "fret": 0}]
}
```

- Measure `start` in seconds from the first WAV sample and `duration` in
  seconds from the note onset. Convert chart ticks or beat positions using
  the chart's tempo map and account for any lead-in in the WAV.
- Number strings from `0` (lowest) to `5` (highest). Count frets from the
  capo, so `fret: 0` sounds the effective open pitch. Supply all six
  sounding open pitches as MIDI numbers in the same order. This example uses
  standard tuning with capo 2. The optional note `pitch` must equal the
  effective open pitch plus fret. The example lead note sounds MIDI 70.
- Use `lead_notes` for the target part, including its chords. Put audible
  accompaniment attacks outside the target part in `rhythm_only_notes`.
  Lead notes drive the alignment check. Rhythm-only notes let the lead
  detector mask those pitches during training.
- For partial technique annotations, set `verified_techniques` on the JSON
  document or each lead note. For example, a list containing only `"bend"`
  means that `techniques: []` confirms the absence of a bend. Other technique
  classes remain unknown. A note may narrow the document's coverage. An empty
  coverage list excludes the note from technique fitting. Set
  `technique_supervision` to `false` to exclude an entire recording from both
  technique heads while retaining its pitch and fingering annotations.

The aligned run writes one training record to `corpus_manifest.json` and an
empty array to `rejected_manifest.json`. To see an alignment rejection, generate
a second pair with the same JSON and audio shifted 180 ms later.

```powershell
uv run --no-sync python scripts/make_local_corpus_example.py scratch/local-adapter/delayed --delay-audio
uv run --no-sync feedback-chart-generation prepare-corpus scratch/local-adapter/delayed --format local --separate none --out scratch/local-adapter/delayed-corpus
Get-Content scratch/local-adapter/delayed-corpus/rejected_manifest.json
```

The delayed run exits with status 1 because it admitted zero pairs. Find the
pair by `source` and check `reason`. This run reports `misaligned_global_lag`.
In `lag_audit`, a positive `best_lag_ms` means
the audio attacks come after the annotated times. `z_best` measures confidence
in that match. Some input errors are reported before a lag audit is available.
Re-run with `--align` and a new output directory to test correction of a
confident offset. Compare `lag_audit.original` with the final audit and check
`applied_shift_sec` in the admitted or rejected record.

```powershell
uv run --no-sync feedback-chart-generation prepare-corpus scratch/local-adapter/delayed --format local --separate none --align --out scratch/local-adapter/corrected-corpus
```

### Train and evaluate

Run the plan first to check corpus hashes, precision, batch size and output paths.
Fitting uses the train split and calibration uses the validation split.

To resume a Stage 1, AudioFret or MuScriptor LoRA run, repeat its command with
`--resume` and the original output directory. Keep the training receipt, latest
state and best checkpoint together. A missing or empty checkpoint stops the run
before the CLI rewrites the receipt. For a fresh run, choose a new output directory
and omit `--resume`.

The three trainers record random generator states at epoch boundaries, including
the generator used for augmentation. They verify the ordered recording splits,
input digests, training settings and selected weights on resume. Keep any
hidden `.pending` checkpoint beside its predecessor. If a process stops after
committing the epoch but before replacing the best weights, the next resume
finishes that exact replacement after verifying both files. Older checkpoints
without these recovery records can still supply starting weights for compatible
models. Use a fresh output directory for such a run.

Stage 1 streams validation predictions through the decoder. It retains the
last frame of each recording and masks padded training frames. AudioFret
checks that pitch, string and fret agree with tuning and capo before building
mel features. When using optional Layer-19 features, regenerate caches that
lack an encoder state receipt.

```powershell
uv run --no-sync feedback-chart-generation train stage1 --corpus scratch/open-corpus --config configs/training/stage1_kong.yaml --vram-tier 16gb --dry-run
uv run --no-sync feedback-chart-generation train stage1 --corpus scratch/open-corpus --config stage1_kong --vram-tier 16gb --pretrained scratch/checkpoints/kong.pth --out runs/training/kong
uv run --no-sync feedback-chart-generation eval-checkpoint --corpus scratch/open-corpus --stage1-ckpt runs/training/kong/best_stage1_wise.pth --out runs/eval/kong
```

| Target | Configuration | Additional inputs |
| --- | --- | --- |
| `stage1` | `stage1_kong`, `stage1_hft` | Matching pretrained Kong or hFT weights. The trainer can use the in-repo model and decoder on a clean checkout. |
| `audiofret` | `audiofret` | AudioFret weights, TART upstream fretting package and tokenizer, and `--stage1-ckpt` for mixed reference and detector MIDI conditioning. |
| `muscriptor-lora` | `muscriptor_lora` | MuScriptor Python runtime and access to upstream base weights. Dual role uses guitar program 29 for lead and 26 for rhythm. |
| `technique-head` | `technique_head` | Acoustic technique labels for fitting and independent validation. |
| `role-classifier` | `role_classifier` | Train and validation songs with lead and rhythm-only labels. |
| `crnn` | `crnn` | Source-aware CQT HDF5 (`--h5`) and its frozen split receipt (`--evaluation-manifest`). See the CRNN workflow below. |

The evaluator defaults to the test split. Use `--split val` for development.
The default live route charts the isolated guitar stem using the admitted tuning.
Select a pipeline via `--preset` and optional `--preset-config`. Use
`--predictions` to score complete `<song_id>.feedpak` or `<song_id>.json`
files offline. The receipt binds the audio, annotations, explicit checkpoint
overrides and predictions to per-song, macro and micro scores. Sustain matching
allows an end-time error of 50 ms or 20% of reference length, whichever is larger.
Bend matching checks five relative positions and the peak within half a semitone.

Use `--compare-baseline runs/eval/baseline/eval_receipt.json` to pair identical
recordings and emit `paired_receipt.json`. Use `--paired-evidence` with a JSON
object containing `independence_receipt`, `listening_receipt` and
`playability` (blind verdicts keyed by source digest). Verdicts stay pending
while the listening review is outstanding.

## Open Datasets & CRNN Training

Train the baseline `GuitarTabCRNN` model from HDF5 CQT + tablature label datasets built from open-source corpora (`src/training/guitarset.py`, `src/training/guitar_techs_midi.py`):

```bash
python scripts/train_crnn.py --config configs/crnn_training.yaml
```

Pass `--h5-path` and `--evaluation-manifest` for your frozen dataset. Compare
`observed_epochs` in the run manifest and the selected checkpoint's
`.sources.json`. These records count windows consumed by completed training
and validation steps. Short verification runs list omitted arrangements,
and full epochs must cover the frozen sampler. The optional `--focal-gamma`
setting defaults to zero, preserving the original binary cross-entropy loss.

Direct `.feedpak`-to-HDF5 training export remains intentionally disabled because generated FeedPak charts are model predictions rather than verified ground-truth annotations (see [feedpak_dataset_export.md](feedpak_dataset_export.md)).

## Lag-Audited Guitar Corpus & Specialist Fine-Tuning

Specialist Stage-1, `AudioFret`, `MuScriptor-Large` LoRA, role-scoring, and technique-head training scripts live in `scripts/`:

- `scripts/finetune_tart_stage1.py` — Fine-tunes Kong CRNN or `hFT-Transformer` Stage-1 pitch detectors on lag-audited guitar audio + JSON note annotations.
- `scripts/finetune_tart_audiofret.py` — Fine-tunes `AudioFret` T5 string/fret decoding and computes WiSE-FT weight interpolations (`alpha=0.70` recommended; never promote unblended `alpha=1.00` without dense-polyphony validation).
- `scripts/finetune_muscriptor_lora.py` — Fine-tunes role-aware `MuScriptor-Large` LoRA adapters.
- `scripts/train_lead_rhythm_classifier.py` & `scripts/train_neural_guitar_heads.py` — Train lightweight JSON-serialized role and technique heads.

## Single-GPU Training Rules

- **Exclusive GPU Lock**: All GPU training scripts acquire `CrossProcessGPULock` (`src/utils/gpu_lock.py`) before allocating CUDA memory. Stop any local `llama-server` or container inference processes before training.
- **Precision & Memory**:
  - Train **Kong CRNN** in **FP32 + TF32** (`bs=4 × grad_accum=2` with `flatten_parameters()`; avoid `bf16` AMP on BiGRU layers).
  - Train **`hFT-Transformer`** with `gradient_checkpointing=True`, `chunk_microbatch=4`, `bf16`, and `lr <= 2.5e-5`.
- **Evaluation Integrity**: Always evaluate on complete detector sequences across artist-disjoint validation/holdout splits; never claim model qualification from simulated fixtures (`--simulate`) or conditional matched-note subsets alone.

## Unseen-Recording Promotion Gate

Confirm exclusion of holdout recordings and artists from training, calibration, prompt examples, and model selection. Record that audit before scoring and keep reserved media and rendered listening examples local.

Run the shipped baseline and the candidate on identical audio, arrangement roles, and QA settings. Score complete charts, including unmatched reference and generated attacks. Record onset F1 within 50 ms and exact string/fret F1 within 50 ms. For sustain F1 require a matched position and an end within the larger of 50 ms or 20% of reference sustain. For bend F1 require matched position and onset, then agreement within 0.5 semitones at the peak and at shared quarter points along the reference sustain. Score only bend events for bend F1 and include unmatched bends. Use 1.0 when both outputs have zero examples of a given event type. Keep the per-case counts with the scored evidence.

Randomize the A/B labels before asking listeners to rate the rendered tab and playability against the mix. Record the majority preference for each recording and retain the attributed listening receipt. Use `tie` for evenly split preferences. Use the same review protocol for every reserved case.

Create a JSON receipt with `baseline_id`, `candidate_id`, `independence_receipt`, `listening_receipt`, and `cases`. Identify both configurations and weight revisions in the run IDs or their receipts. Each case needs `archive_sha256`, `baseline` and `candidate` metric dictionaries (`onset_f1_50ms`, `string_fret_f1_50ms`, `sustain_f1`, `bend_f1`), and `playability` (`baseline`, `candidate`, or `tie`).

Pass the same local cohort manifest used for the independence audit. Freeze it before scoring. It is a JSON array with a unique lowercase `archive_sha256` for each recording. The public checkout leaves cohort identities with the evaluation owner.

```bash
python scripts/check_holdout_promotion.py path/to/paired-receipt.json --reserved-identities path/to/reserved-identities.json
```

Require a passing comparison and include its receipt reference when proposing a shared default. Each mean F1 must meet or exceed the baseline and the blinded verdicts must collectively tie or favor the candidate. Keep a reserved set frozen for confirmation and use a separate development set when tuning after a failed gate.
