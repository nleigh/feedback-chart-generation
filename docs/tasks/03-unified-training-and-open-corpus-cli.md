# Track 03 — Open Corpus Preparation & Unified Model Training CLI

**Goal:** Make dataset preparation and model training turnkey in the standalone open-source repository by (1) adding a single `prepare-corpus` command for open tablature formats (GuitarSet, GuitarTechs, MusicXML, GP5, JAMS), (2) deduplicating ~2,500 lines across the standalone `scripts/finetune_*.py` scripts into reusable `src/training/` modules, and (3) exposing `feedback-chart-generation train` and `eval-checkpoint` subcommands with VRAM-tier YAML configs.

---

## Task `T-TRAIN-1`: Open Tablature Corpus Builder (`prepare-corpus`)

- **Read First:**
  1. `src/training/guitarset.py` (all lines)
  2. `src/training/guitar_techs_midi.py` (all lines)
  3. `src/ml/chart_arrangement_enhancer.py` (`import_and_align_external_tab` MusicXML reader)
  4. `scripts/finetune_tart_stage1.py` (lines 1–120, 340–420 — expected `corpus_manifest.json` and `annotations.json` schema)
  5. `scripts/train_neural_guitar_heads.py` (lines 40–130 — technique `annotations.json` schema)
- **Problem Diagnosis:**
  - The specialist fine-tuning scripts (`finetune_tart_stage1.py`, `finetune_tart_audiofret.py`, `finetune_muscriptor_lora.py`, `train_neural_guitar_heads.py`, `train_lead_rhythm_classifier.py`) all expect a `corpus_manifest.json` pointing to per-song `annotations.json` + `16 kHz` / `22.05 kHz` WAV stems, **but the public repository currently has no CLI tool to build that corpus directory from open datasets or user-supplied audio + MusicXML/GP5/JAMS files!**
- **Implementation Spec:**
  1. Define a versioned Pydantic v2 schema (`CorpusSongRecord`, `CorpusAnnotations`, `CorpusManifest` in `src/training/corpus_schema.py`) backward-compatible with all five training scripts (`lead_notes`, `rhythm_only_notes`, `effective_open_midi`, `lag_audit`, `split`, `artist_key`, `audio_sha256`).
  2. Create `src/training/open_corpus_builder.py`:
     - Adapters for:
       - **GuitarSet** (`verified_archive` + JAMS note/pitch-contour parser from `src/training/guitarset.py`)
       - **GuitarTechs** (`read_guitar_techs_midi` from `src/training/guitar_techs_midi.py`)
       - **Local Folder Pairs** (`song.wav`/`.flac`/`.mp3` paired with `song.musicxml`, `song.gp5` via a lightweight GP5 note reader or MusicXML, `song.jams`, or `annotations.json`)
     - Optional stem separation (`--separate auto|roformer|demucs|none`, defaulting to `none` when inputs are already isolated guitar stems like GuitarSet/GuitarTechs, or `auto` for full mixes).
     - **2D Pitch-Specific CQT Lag Gate**: Compute symmetric CQT onset lag between audio and tab notes; reject misaligned recordings (`|lag| > 35 ms` or `z < 2.2`, configurable via `--max-lag-ms`) unless `--align` is explicitly requested on user rehearsal stems.
     - **Leak-Free Splitting**: Group strictly by normalized `artist_key` (and player/style ID for GuitarSet) into deterministic `train` / `val` / `test` splits (`80 / 10 / 10`), honoring an optional `--exclude-identities <json>` holdout file.
  3. Expose `feedback-chart-generation prepare-corpus` in `src/cli.py`.
- **Verification & Acceptance:**
  - Add `tests/training/test_open_corpus_builder.py` synthesizing 6 multi-artist WAV + MusicXML/JAMS fixtures (including 1 intentionally `+180 ms` misaligned track), verifying:
    1. The misaligned track is rejected by the lag gate with a structured reason in `rejected_manifest.json`.
    2. Admitted tracks emit valid `16 kHz` / `22.05 kHz` float32/PCM WAVs, `annotations.json`, and artist-disjoint `corpus_manifest.json`.
    3. Both `GuitarCorpusStage1Dataset` and `GuitarCorpusMuscriptorDataset` load the generated corpus directly without modification.

---

## Task `T-TRAIN-2`: Extract Shared `StemWindowDataset` & `TrainingRunner` into `src/training/`

- **Read First:**
  1. `scripts/finetune_tart_stage1.py` (1,458 lines)
  2. `scripts/finetune_tart_audiofret.py` (1,706 lines)
  3. `scripts/finetune_muscriptor_lora.py` (1,223 lines)
  4. `src/utils/gpu_lock.py` and `src/training/guitar_augmentations.py`
- **Problem Diagnosis:**
  - Over **4,300 lines** live in `scripts/finetune_*.py` with heavy copy-paste duplication across:
    - Manifest filtering, artist-disjoint split assertions, and lazy `soundfile.SoundFile` frame-offset windowing (`sf.SoundFile.seek` + `read`)
    - `CrossProcessGPULock` acquisition, deterministic seed setup, and precision guards (e.g., enforcing FP32+TF32 for Kong CRNN BiGRUs vs. `bf16` + gradient checkpointing for `hFT-Transformer` / `MuScriptor`)
    - Exponential Moving Average (`EMA`, decay `0.995`), WiSE-FT weight interpolation (`(1 - alpha) * pretrained + alpha * finetuned`), atomic checkpoint saving with SHA-256 digests, and JSON run receipts.
- **Implementation Spec:**
  1. Create `src/training/stem_window_dataset.py`:
     - Reusable `LazyGuitarStemChunkDataset` supporting configurable `sample_rate` (`16000` or `22050`), `window_sec`, `hop_sec`, `lead_notes`, `rhythm_only_notes` masking (`mask_roll = 0` so unannotated rhythm bleed is never penalized as a false positive), and waveform augmentations (`src/training/guitar_augmentations.py`).
  2. Create `src/training/wise_ft.py`:
     - Generic, state-dict-key-verified `interpolate_wise_ft(pretrained_state, finetuned_state, alpha: float)` with explicit guard warning against promoting unblended `alpha=1.00` without dense-polyphony validation, plus `EMAWeights` helper.
  3. Create `src/training/runner.py`:
     - Shared `TrainingConfig` (Pydantic v2) + `ManagedTrainingSession` context manager handling `CrossProcessGPULock`, VRAM tier auto-batching (`8gb`, `16gb`, `24gb+` via `src/utils/device.py`), gradient accumulation, precision policy enforcement (explicitly blocking `bf16` AMP on `kong_crnn` BiGRUs!), checkpointing, and `training_receipt.json` emission.
  4. Refactor `scripts/finetune_tart_stage1.py`, `scripts/finetune_tart_audiofret.py`, and `scripts/finetune_muscriptor_lora.py` to import these shared building blocks from `src/training/` so each script drops to `< 350` lines while preserving existing CLI flags and behavior.
- **Verification & Acceptance:**
  - Add unit tests in `tests/training/test_stem_window_dataset.py`, `tests/training/test_wise_ft.py`, and `tests/training/test_runner_policies.py` (including testing that `kong_crnn` rejects `bf16` AMP and `rhythm_only_notes` produce `mask_roll == 0`).
  - Existing `tests/training/test_finetune_muscriptor_lora.py` and `tests/training/` suites pass 100%.

---

## Task `T-TRAIN-3`: Unified `feedback-chart-generation train` CLI & YAML Training Configs

- **Read First:**
  1. `src/cli.py`
  2. `configs/` (`crnn_training.yaml`, `gemma_qlora.yaml`)
  3. `scripts/train_crnn.py`, `scripts/train_neural_guitar_heads.py`, `scripts/train_lead_rhythm_classifier.py`
- **Problem Diagnosis:**
  - Users currently have to discover 6 different scripts in `scripts/` with inconsistent flag names (`--corpus-dir` vs `--h5_path`, `--out` vs `--output-dir`, `--epochs` vs `--max-steps`).
- **Implementation Spec:**
  1. Add clean, documented YAML training configs under `configs/training/`:
     - `stage1_kong.yaml` (FP32+TF32, EMA `0.995`, rhythm masking)
     - `stage1_hft.yaml` (`bf16`, `gradient_checkpointing: true`, `chunk_microbatch: 4`, `lr: 2.0e-5`)
     - `audiofret.yaml` (mixed GT + Stage-1 noisy MIDI conditioning, WiSE-FT `alpha: 0.70`)
     - `muscriptor_lora.yaml` (dual-role Program `29` Lead / Program `26` Rhythm LoRA + safetensors merge)
     - `technique_head.yaml` (16-D acoustic note features -> 6-class MLP JSON head)
     - `role_classifier.yaml` (sign-constrained L2 Lead/Rhythm classifier)
  2. Add `feedback-chart-generation train <target>` subcommand (`stage1`, `audiofret`, `muscriptor-lora`, `technique-head`, `role-classifier`, `crnn`):
     ```bash
     feedback-chart-generation train stage1 --corpus scratch/open-corpus --config configs/training/stage1_kong.yaml --vram-tier 16gb
     ```
     Include `--dry-run` (validates corpus manifest, prints resolved model parameter count, precision policy, batch/grad-accum schedule, and output paths without starting GPU training).
- **Verification & Acceptance:**
  - Add `tests/training/test_unified_train_cli.py` running `--dry-run` across all 6 targets against a tiny synthetic corpus in `tmp_path` and asserting valid config resolution and exit code `0`.

---

## Task `T-TRAIN-4`: Turnkey Checkpoint Evaluation & Lockfile Generator (`eval-checkpoint`)

- **Read First:**
  1. `src/training/pitch_event_metrics.py`, `src/training/event_metrics.py`
  2. `scripts/check_holdout_promotion.py`
  3. `src/utils/model_bootstrap.py` (`_read_lock` schema)
  4. `docs/training.md` ("Unseen-Recording Promotion Gate")
- **Problem Diagnosis:**
  - After training a custom checkpoint, users need a single reproducible command to score it on held-out `val`/`test` recordings (complete sequences, including unmatched reference and generated attacks) and compare it against their baseline before promoting it into `MODELS_DIR`.
- **Implementation Spec:**
  1. Create `src/training/checkpoint_evaluator.py` + `feedback-chart-generation eval-checkpoint`:
     - Runs complete-sequence evaluation over the `val` or `test` split of a `corpus_manifest.json` using any registered pipeline preset or explicit checkpoint override (`--stage1-ckpt`, `--audiofret-ckpt`, `--muscriptor-ckpt`, `--technique-head`).
     - Computes and writes `eval_receipt.json` with per-song and macro/micro `onset_f1_50ms`, `pitch_f1_50ms`, `string_fret_f1_50ms`, `sustain_f1`, and `bend_f1`, plus SHA-256 digests of evaluated checkpoints and audio.
     - Optional `--compare-baseline <baseline_receipt.json>` mode that emits a paired receipt compatible with `scripts/check_holdout_promotion.py` and prints a clear pass/regression table.
  2. Update `docs/training.md` with the end-to-end 3-command workflow:
     `prepare-corpus` → `train <target>` → `eval-checkpoint`.
- **Verification & Acceptance:**
  - Unit tests in `tests/training/test_checkpoint_evaluator.py` verifying metric calculation, paired comparison output compatibility with `scripts/check_holdout_promotion.py`, and SHA-256 provenance binding.
  - Full repo gate (`ruff`, `mypy src`, `pytest`, `scripts/ci_check.py`) passes 100%.

## GuitarSet Qualification

The 2026-12-03 Windows pilot used [GuitarSet 1.1.0](https://zenodo.org/records/3371780)
with the release microphone audio and the existing performer- and progression-disjoint
partitions. The final builder admitted all 120 eligible recordings into 80 train,
20 validation, and 20 test cases. A one-sample bound on tail rounding keeps valid
final sustains inside the resampled WAV. The builder writes float32 WAVs with
deterministic headers. An independent rebuild of one test recording reproduced
both WAV hashes and the annotation hash.

The initial pilot fit used 72 train and 18 validation recordings before the tail
fix. It ran one FP32+TF32 Kong epoch with seed 42, 64 ten-second training windows,
and 16 optimizer steps on an RTX 5090. The trainer retained the pretrained
weights as its validation winner. For the paired qualification we froze an
85% WiSE-FT blend of the final trained weights against those pretrained weights.

| Artifact | SHA-256 |
|---|---|
| GuitarSet `annotation.zip` | `8daa02e6417ccca1685feb44b135e95928ad7037e5032ecb326b5791856fda99` |
| GuitarSet `audio_mono-mic.zip` | `237cdc58353d25c3c9683f4565a0f1cf2db30a9051abca545a919f8f1296dc28` |
| Pretrained Kong baseline | `932f98115407e896bfd34f1af498223ceab3b36da774798aefc43b629736c994` |
| Fine-tuned qualification blend | `275eb1b2a922a53657cd97884c905509abf9fe1c4dfa0ba091eb33b145b738d0` |
| Paired evaluation receipt | `2769b15494eb9eef8a3521980128532dc41f1b854161b4107c631dc3bc450b65` |

Both checkpoints charted the same 20 complete test recordings with the `fast`
preset and DSP technique rules. The fit and test manifests shared no artist or
source digest. All 40 FeedPak exports passed package validation and matched the
prediction hashes in their receipts.

| Macro F1 | Baseline | Candidate |
|---|---:|---:|
| Onset at 50 ms | 0.932717 | 0.934315 |
| Pitch at 50 ms | 0.919342 | 0.923283 |
| String/fret at 50 ms | 0.457854 | 0.448602 |
| Sustain | 0.240550 | 0.242371 |

The reference labels contain zero bend curves, so the run does not establish
bend accuracy. The string/fret regression blocks candidate promotion. The
[reserved unseen-recording promotion gate](../training.md#unseen-recording-promotion-gate)
still requires its own independence and blind playability evidence.

### GuitarSet development comparison

On 2026-12-04, two frozen WiSE blends of the clean-checkout pilot were
compared with the pretrained Kong baseline on the same 20 complete GuitarSet
validation recordings from one performer. All three runs used the `fast`
preset, isolated guitar, and DSP technique rules. All 60 FeedPak exports
passed package validation and matched their prediction hashes.

| Macro F1 | Pretrained | WiSE 0.25 | WiSE 0.50 |
|---|---:|---:|---:|
| Onset at 50 ms | 0.854264 | 0.849883 | 0.849438 |
| Pitch at 50 ms | 0.808290 | 0.808426 | 0.808698 |
| String/fret at 50 ms | 0.473844 | 0.479595 | 0.505873 |
| Sustain | 0.230327 | 0.256691 | 0.276258 |

Both blends missed the development criterion of a strict string/fret gain
with no metric regression. WiSE 0.50 matched 11 more onsets and produced
36 more unmatched onsets than the baseline. Uniform shifts of ±10 and ±20 ms
reduced onset F1 for both blends. The labels contain zero reference bend
curves. The reserved cohort remains unscored.

Development receipt SHA-256 `a8e01bed26e26496f6e15a32f21c80d7ef2d9b00c73b0e6a0980bd8147361963`.

### Kong onset-threshold follow-up

Re-ran the frozen WiSE 0.50 checkpoint on the same 20 validation recordings
with the Kong onset threshold raised from 0.21 to 0.23. Seven Stage-1 MIDI
files changed, and all 20 new FeedPak exports passed package and checksum
validation.

| Macro F1 | Pretrained at 0.21 | WiSE 0.50 at 0.21 | WiSE 0.50 at 0.23 |
|---|---:|---:|---:|
| Onset at 50 ms | 0.854264 | 0.849438 | 0.849391 |
| String/fret at 50 ms | 0.473844 | 0.505873 | 0.505809 |
| Sustain | 0.230327 | 0.276258 | 0.277004 |

The higher threshold produced four fewer onsets and two fewer matches
compared with the same blend at 0.21. The candidate missed the development
criterion, so the separate GuitarSet confirmation and reserved evaluation
remain pending. All changes to the threshold were confined to the
experiment process.

Calibration decision SHA-256 `0e129a9fd51a1de7fb518fa849ef21d628ca90ba274c8be4ce6c440da2699c30`.
