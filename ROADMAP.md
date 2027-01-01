# Roadmap

This document tracks the shipped capabilities and remaining hardware-, model-hosting-, or human-gated engineering milestones for the **FeedBack Chart Generation Pipeline**.

## Current delivery plan

Studio now supports named snapshots, pulse corrections and selective repeat
edits. GP5 and MusicXML reports expose conversion changes. The next checks
are to audition flagged events across independent readers, compare pulse
choices on unseen recordings and exercise recovery with real long-running
jobs. Evaluate [optional stem separation](docs/stem-fission.md) against
the same source material before considering any change to automatic mode.

**Production release remains on hold.** Start with the [13 open stabilisation tasks](docs/tasks/11-stabilisation.md).
The [task index](docs/tasks/README.md) records the detailed acceptance checks and distinguishes experiments from approved defaults.

The [14 charting research tasks](docs/tasks/12-15-charting-research.md) extend phases 12–15.
Prioritise [Bass attacks](docs/tasks/12-15-charting-research.md#r-01--p0--prevent-false-and-missing-bass-attacks), [pulse selection](docs/tasks/12-15-charting-research.md#r-02--p0--preserve-the-intended-pulse-and-bar-positions) and [corpus admission](docs/tasks/12-15-charting-research.md#r-03--p0--audit-source-eligibility-and-test-alignment-failures) before evaluating new models.

| Phase | Work | Exit decision |
|---|---|---|
| [11](docs/tasks/11-stabilisation.md) | Stabilise the pipeline, editor and distribution | Reproduce each failure and verify recovery for the selected profile. |
| [12](docs/tasks/12-13-musical-quality.md#phase-12--find-and-reduce-audible-errors) | Measure musical accuracy | Trace audible errors to their source and compare corrections on new performances. |
| [13](docs/tasks/12-13-musical-quality.md#phase-13--qualify-data-train-candidates-and-decide-promotion) | Qualify data and models | Verify lineage, compare frozen candidates and record a blind promotion or rejection decision. |
| [14](docs/tasks/14-15-editing-and-arrangements.md#phase-14--find-hear-and-correct-mistakes) | Review and edit phrases | Demonstrate aligned A/B listening, locked edits, selective regeneration and recovery. |
| [15](docs/tasks/14-15-editing-and-arrangements.md#phase-15--choose-and-practise-a-playable-arrangement) | Arrange and practise | Verify original notes, playable variants, practice controls and player feedback. |
| [16](docs/tasks/16-17-operations-and-release.md#phase-16--consolidation-and-deployment) | Consolidate execution and deployment | Reproduce supported installations, interruption recovery and bounded resource use. |
| [17](docs/tasks/16-17-operations-and-release.md#phase-17--release-and-rollback) | Rehearse release and rollback | Attach evidence for the exact build, verify rollback and approve each profile separately. |

---

## Shipped Baseline (`main`)

- **P3.4 — Modular Stage Registry, Open Training CLI & Docs.** Tracks 01–03 shipped in `7cb79b3` and `08b0678`. The stage registry, presets, Chart Studio selector, setup guides, and unified corpus, training, and checkpoint evaluation commands are available. [Task index](docs/tasks/README.md)
- **Track 03 GuitarSet qualification.** Verified corpus preparation, a GPU training pilot, and paired evaluation over 20 complete test recordings. Validated all 40 FeedPak exports. The candidate's string/fret regression keeps it experimental. [Qualification results](docs/tasks/03-unified-training-and-open-corpus-cli.md#guitarset-qualification)
- **Linux container charting.** Built and exported the Linux image from `8c430a7` with the locked ML dependencies. Verified CLI startup and CUDA execution on an RTX 5090. The packaged smoke check served Studio, authenticated a synthetic guitar upload, and downloaded a validated FeedPak with 10 lead notes from native Stage-1 and AudioFret. The Linux process-group timeout test also passed in the earlier Linux container run. [Docker quickstart](docs/getting-started.md#docker-quickstart)

- **V10 Specialist Audio-to-Tab Workflow (`src/pipeline/song_workflow.py`)**: 6-stem `BS-Roformer-SW` / `htdemucs_6s` separation, stereo Lead/Rhythm role isolation, full-song Toeplitz FIR hardware-looper cancellation with intro build preservation, Kong Stage-1 + WiSE-FT (`α=0.70`) `AudioFret` T5 (`--analysis-min-dur-sec` supported) + symmetric `MuScriptor-Large` LoRA corroboration, Pass-2 Viterbi fretboard decoding, multi-point CQT bend extraction, and `NeuralGuitarTechniqueHead`.
- **Native In-Repo Stage-1 & `AudioFret` Inference (`src/ml/tart_stage1.py`, `src/ml/tart_audiofret.py`, `src/ml/tart_native.py`, `src/ml/audiofret_vocabulary.py`)**: Pure-PyTorch Kong Stage-1 CRNN + `hFT-Transformer` and `AudioFret` T5 inference running natively inside the primary Python environment without `torchlibrosa` or an external `scratch/tart-trial` checkout (with `--backend native|legacy|auto` in `scripts/tart_transcribe.py`).
- **Clean-Room `TabCNN`, Modular ML Pipeline & Acoustic Cache**: Clean-room `SpectrogramConvFrontend` (with 3/4-tuple optional head support), modularized refiner/reviewer submodules (`tab_note_acoustics.py` + `AcousticNoteCache`, `note_consensus.py`, `technique_detector.py`, `qa_audio_preview.py`, `qa_sheet_renderer.py`), and deduplicated vision-jury queuing.
- **Spotlight Edge-Case Hardening & Musicality (`src/ml/spotlight_arranger.py`, `src/ml/spotlight_musicality.py`, `src/ml/motif_unifier.py`)**: Speech vs. sung-melody & looped-chant veto, absolute pre-normalization dBFS floor for quiet/drum-only stems, shortened-sustain `bend_points` (`bnv`) clipping, cross-stem rootless neo-soul chord shells (`maj7`, `m7`, `7`, `m9`, `maj9`, `add9`, `6`, `sus2`, `7sus4`), continuous-`f0` horn/vocal articulation translation, 1-bar pocket fills during `>=1.4s` rests, deterministic motif unification & hand-physics bottleneck solver (`--unify-motifs`), and boundary-pinned VLM voicing validation (`filter_boundary_safe_voicing`, vision-only `attach_audio=False` Task B option).
- **Beat, Odd-Meter, Structure, Vocal F0 & Bass SOTA (`src/audio/beat_meter_tracker.py`, `src/ml/structure_segmenter.py`, `src/ml/vocal_pitch.py`, `src/ml/bass_transcriber.py`)**: `Beat This!` downbeat/odd-meter (`4/4`, `3/4`, `5/4`) tracking with pulse repair, `allin1` 4-stem section segmentation, backend-selectable CPU vocal F0 extraction (`--backend auto|swiftf0|rmvpe|pyin` with cache identity & empty-WAV guard), and dedicated bass transcription (`<400 Hz` re-attack splitting, pick vs. fingered detection, tunings down to `B0`).
- **Multi-Arrangement, FeedPak `1.2+` & Open-Format Export**: Lead, Looper Build, Bass Guitar, Spotlight multi-instrument arranger, multitrack 6-stem mixer packaging, `song_timeline.json` & `keys.json` scale overlays, engraved staff scores (`feedpak_notation.py`), pitched vocal karaoke (`feedpak_karaoke.py`), drum/keys highways (`feedpak_drums_and_keys.py`), 5-level Dynamic Difficulty, Guitar Pro `.gp5` export (`gp5_exporter.py`), stereo A/B & click QA renders (`qa_renders.py`), and MusicXML 4.0.
- **Long-Audio (>10 min) Splitter & Cross-Platform Chart Studio (`scripts/chart_long_audio.py`, `gui/`, `src/api/server.py`)**: Streaming `ffprobe`/`ffmpeg` concert/album splitter with SHA-256 segment/feedpak verification, partial `--parts` manifest preservation, and `--verify-complete`; single-command cross-platform `feedback-chart-generation studio` launcher serving built `gui/dist` SPA assets alongside the FastAPI API.
- **Portable Configuration, Device Portability, Model Bootstrap & Cloud Frontier QA**: Stdlib-only `src/config.py`, `src/utils/device.py` (CUDA VRAM tiers, Apple Silicon `mps`, CPU fallback), `src/utils/model_bootstrap.py` (`feedback-chart-generation setup-models`), `src/agents/frontier_qa.py` (`GEMINI_API_KEY` / `OPENAI_API_KEY` / `ANTHROPIC_API_KEY`), unified CLI (`chart`, `chart-long`, `serve`, `studio`, `setup-models`, `doctor`, `validate`), and minimal core wheel qualification.

---

## Release Gates

- **Unseen-recording promotion gate.** The GuitarSet blends improved exact string/fret and sustain. A small increase in the Kong onset threshold left the onset regression unresolved. Qualify a candidate on the development set before running the paired baseline and candidate on the reserved artist-disjoint cohort and collecting blind playability judgments. [Onset-threshold follow-up](docs/tasks/03-unified-training-and-open-corpus-cli.md#kong-onset-threshold-follow-up) · [Holdout protocol](docs/training.md#unseen-recording-promotion-gate)

## Remaining Milestones (External / Hardware / Human-Gated)

1. **P1.2b — Hugging Face Hub Checkpoint Publishing**
   - Upload the versioned specialist weights (~211 MiB fine-tuned bundle) to a public Hugging Face repository and publish an immutable revision and a trusted model lock with SHA-256 digests. Publish `MuScriptor` fine-tunes strictly as LoRA adapter deltas (never merged gated CC BY-NC 4.0 base weights) with matching upstream and training-corpus license tags.
2. **P2.3b — Full-Corpus `NeuralGuitarTechniqueHead` v2 Promotion (GPU Training)**
   - Scale and validate `technique_head_v2_1200.json` (150-song v2 trained: Palm Mute F1 `+0.181`, Macro F1 `0.5044`; 26-D pitch/chroma/interval MLP + 3-window bend segmentation staged) and benchmark against the **TART v2 (`arXiv:2609.11904`) `160K` multi-label `Conv1D-BiGRU` temporal sequence head + frozen `MuScriptor` Layer-19 (`100 Hz`) tap** (`T-R26-3`, `T-R26-4` in [Track 04](docs/tasks/04-post-tart-2025-2026-research-roadmap.md)) across expanded open guitar technique corpora (`EG-IPT`, `Guitar-TECHS`, `GOAT`); require the full MQ-13 gate, including blind playability, before promotion.
3. **P3.3 — Centered Dual-Guitar Sub-Separation & Distributed Worker Recovery**
   - Evaluate the existing **note-activity-conditioned 2-guitar separation with Permutation-Invariant Training (PIT) + mixture consistency** (`arXiv:2507.01172`, `T-R26-6` in [Track 04](docs/tasks/04-post-tart-2025-2026-research-roadmap.md); gated on `Beyond SDR` `arXiv:2609.04224` `p-centre` transient preservation alongside `Mel-Band RoFormer`) and harden Redis multi-worker restart/cancellation under load.

---

## Post-TART (2025–Late 2026) Research Upgrade Queue ([Track 04 Playbook](docs/tasks/04-post-tart-2025-2026-research-roadmap.md))

See the [research inventory](docs/tasks/README.md#research-inventory) for existing prototypes and outstanding tests. Self-contained implementation specs, mathematical formulations, file targets, verification gates, and copy-paste session prompts live in [docs/tasks/04-post-tart-2025-2026-research-roadmap.md](docs/tasks/04-post-tart-2025-2026-research-roadmap.md):

- **`T-R26-1` (`P4` — Code-Only QA):** `ChartGenEval` (`arXiv:2607.12857`) reference-free multi-grid phase estimator `S(δ)` (`< 3 ms` global shift recovery), `p99` timing / `p95` local-NPS spike / banded `4-gram` collapse diagnostics, and `Beyond SDR` (`arXiv:2609.04224`) separator `p-centre` transient drift audit.
- **`T-R26-2` (`P3` — Code-Only / `AudioFret`):** `Noise2Fret` (`arXiv:2608.30854`) 3-channel Spectral Brightness (`> 1.5 kHz`) + Spectral Flux `AudioFret` note patches (zero-init `1→3` warm-start), differentiable playability auxiliary losses (`L_pos`, `L_str`, `L_span`; excluding `L_CoF`), and explicit `NOTE_ON/OFF_PITCH` decoder mode (`arXiv:2607.26440`).
- **`T-R26-3` (`P1` — `P2.3b`):** TART v2 (`arXiv:2609.11904`) `160K`-param temporal `Conv1D-BiGRU` multi-label sigmoid technique head over `(128 × 92)` per-note frame sequences + `EG-IPT` / `Guitar-TECHS` / `GOAT` corpus adapters.
- **`T-R26-4` (`P2` — Continuous Foundation Latents):** Frozen `MuScriptor` encoder Layer-19 (`100 Hz`) continuous hidden-state tap (`arXiv:2610.14955`, `arXiv:2607.08168`) bypassing discrete-MIDI cascade error propagation.
- **`T-R26-5` (`P5` — Stage-1 & Dynamics):** Stage-1 `30 s` window + 2,000-step clean rewind curriculum (`arXiv:2609.11904`), Sim2Real frozen velocity submodule (`arXiv:2606.24912`) for accents/ghost notes, and optional Rhythm strumming-direction head (`arXiv:2508.07973`).
- **`T-R26-6` (`P6` — `P3.3`):** `GuitarDuets` (`arXiv:2507.01172`) note-activity-conditioned centered dual-guitar separation with PIT + L1 mixture consistency.
- **`T-R26-7` (`P7` — High-Gain `hFT` & Rare-Class Synth):** `TIT` (`arXiv:2504.07406`) `-12 dBFS` + SimCLR amp-tone cross-attention on `stage1_hft.py` frequency blocks and controllable flow-matching Tab→Audio synthesis (`arXiv:2510.21872`, `arXiv:2610.36786`) for rare minority techniques.
- **`T-R26-8` (`P8` — Corpus Scaling & Sub-Frame Alignment):** `NoteEM` (`ICML 2022`) / Riley et al. (`arXiv:2402.15258`) monotonic DTW alignment against frozen Stage-1 onset posteriors (`±150 ms` local slack, `< 8 ms` MAE) to rescue drifting/rubato audio+tab corpora.
