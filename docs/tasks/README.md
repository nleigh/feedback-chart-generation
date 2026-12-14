# Task register and implementation playbooks

[Roadmap](../../ROADMAP.md) · [Release evidence](../production-readiness.md) · [Tests](../testing.md)

**14 December 2026 · Production release on hold.** Thirteen findings in the portable workflow still need acceptance evidence. Start with [cache integrity, job cancellation and review coverage](11-stabilisation.md).

## Order of work

1. Secure the existing workflow and reconcile candidate changes. Reproduce failures on a clean build.
2. Freeze a development benchmark, verify scoring and investigate attacks, bass repeats and attribution before model changes.
3. Establish synchronised listening, review queues and passage locks before selective regeneration.
4. Compare candidates only after data admission. Keep the reserved cohort closed until MQ-13.
5. Rehearse clean installation, restart, player review and rollback for each advertised profile.

Phases group work by outcome. Begin prerequisites such as corpus checks and
stable event IDs early. Optional research and practice ideas can remain deferred
for a core release. They become acceptance requirements when advertised.

## Open register

| Phase | Task IDs | Work and dependencies |
|---|---|---|
| 11 | A02, A05, A06, A08 | [Cache identity, long recordings, GPU ownership and QA](11-stabilisation.md#pipeline-and-review) |
| 11 | E09, E12 | [Browser recovery and independent export checks](11-stabilisation.md#studio-and-export) |
| 11 | S03, S04, S06, S07, S08, S10, S12 | [Services, retention, environment and CI evidence](11-stabilisation.md#service-and-distribution) |
| 12 | MQ-01 to MQ-08 | [Regression fixtures, detector errors, roles, fingering, singing and reviewer value](12-13-musical-quality.md) |
| 13 | MQ-09 to MQ-13 | [Independent sources, training comparisons, registry and promotion](12-13-musical-quality.md#phase-13--qualify-data-train-candidates-and-decide-promotion) |
| 14 | ED-01 to ED-09 | [Listening, scoped corrections, history, library and delivery](14-15-editing-and-arrangements.md) |
| 15 | ED-10 to ED-16 | [Arrangement variants, Voice, difficulty, preferences and practice](14-15-editing-and-arrangements.md#phase-15--choose-and-practise-a-playable-arrangement) |
| 16 | OP-01 to OP-11 | [Contracts, stage consolidation, recovery, diagnostics and installation profiles](16-17-operations-and-release.md) |
| 17 | OP-12 to OP-14 | [Hosted checks, release rehearsal and rollback](16-17-operations-and-release.md#phase-17--release-and-rollback) |

### Charting research

[14 open tasks with controls and decision criteria](12-15-charting-research.md) extend the phase
plans above. Track these IDs separately from the original audit findings.

| Priority | Tasks | Start here |
|---|---|---|
| P0 | R-01 to R-03 | [Bass attacks](12-15-charting-research.md#r-01--p0--prevent-false-and-missing-bass-attacks), [tempo and meter](12-15-charting-research.md#r-02--p0--preserve-the-intended-pulse-and-bar-positions), [source and alignment checks](12-15-charting-research.md#r-03--p0--audit-source-eligibility-and-test-alignment-failures) |
| P1 | R-04 to R-09 | [Beat decoders, instrument attribution, whole-song context, bends and string evidence](12-15-charting-research.md#r-04--p1--compare-beat-decoders-on-identical-activations) |
| P1 | R-10 and R-11 | [Expert chord paths and lyric alignment](12-15-charting-research.md#r-10--p1--rank-chord-sequences-using-expert-playing-examples) |
| P2 | R-12 to R-14 | [Individual note audition, video and personalised practice](12-15-charting-research.md#r-12--p2--audition-an-estimated-individual-note) |

### Integration and compatibility

**IN-02 · P1 · Open.** For each portable change record its source and target
revisions, dependencies, affected contracts, fixtures and intentional differences.
Review outgoing fixes as well as incoming changes. Keep this distribution
self-contained. Test the installed demo, preset overrides, decoding, chord
expansion, export timing, stale reviews and worker recovery on generated inputs.
Require a reviewed diff and passing scope checks. Hold unclassified files.

**IN-03 · P1 · Open.** Reconcile the task index with the actual modules, CLI
routes and built assets. Compare source and installed output on the same fixtures
and record each difference. Require hosted checks on the actual integration
revision, refresh S12 and link results in the release record. Historical image
results apply only to the revision tested.

## Research inventory

Use the [Track 04 playbook](04-post-tart-2025-2026-research-roadmap.md) for
original designs. The inventory below records source coverage on this candidate.
A test file shows where to start. It cannot establish a trained model's quality.

| Track 04 | Existing evidence or gap | Next decision |
|---|---|---|
| T-R26-1 | `tests/training/test_chart_eval_diagnostics.py` | MQ-02 · Compare detected errors with independent annotations. |
| T-R26-2 | `tests/ml/test_audiofret_spectral_and_playability.py` | MQ-06 · Verify warm-start parity and blind fingering preference. |
| T-R26-3 | `tests/ml/test_temporal_technique_head.py` | MQ-10 · Compare against the current and v2 heads at full scale. |
| T-R26-4 | `tests/ml/test_muscriptor_layer19_tap.py` | MQ-10 · Measure incremental value with frozen features. |
| T-R26-5 | `tests/training/test_stage1_rewind_and_frozen_velocity.py` | MQ-11 · Check dynamics, curriculum and chunk seams separately. |
| T-R26-6 | `tests/audio/test_dual_guitar_pit_separator.py` | MQ-05 · Measure role accuracy, lost attacks and drift on real mixes. |
| T-R26-7 | `tests/ml/test_hft_tone_conditioning.py` | MQ-11 · Evaluate tone conditioning separately from proposed rare-technique synthesis. |
| T-R26-8 | The posterior aligner used in the research design is absent here. Evaluate feasibility on permitted open data before adding a portable implementation. | MQ-09 · Check admission, alignment and confidence masks. |

## How to close a task

P0 blocks its named decision, P1 covers correctness and core delivery, and P2
covers supporting work. Audit severity is separate from experiment priority.
A guarded path must stay disabled until its acceptance cases pass.
For each task update this register and link the implementation or experiment
report. Reuse evidence across tasks that share a test. Keep sensitive evidence
local and reference a redacted summary.

| ID and scope | Owner and date | Status | Revision and environment | Test, expected and observed result | Evidence, decision and remaining limitations |
|---|---|---|---|---|---|
| Task ID and release profile | Implementer and reviewer | Open, active, blocked, verified or deferred | Commit, model and build hashes where applicable | Reproduction command, controls, failures and skipped checks | Report link, rollback path or reason for rejection |

A rejected experiment may be complete. Keep implementation, installation,
live exercise, musical validation and default approval separate. A deferred
task needs a reason and a condition for reopening it.

## Shipped Tracks

| Track | File | Tasks | Status | Summary |
|---|---|---|---|---|
| **Track 01** | [01-readme-and-docs-overhaul.md](01-readme-and-docs-overhaul.md) | `T-DOC-1` .. `T-DOC-3` | Shipped | Installation and model downloads, Chart Studio docs, test-data instructions, and the extension guide. |
| **Track 02** | [02-modular-pipeline-and-plugin-registry.md](02-modular-pipeline-and-plugin-registry.md) | `T-MOD-1` .. `T-MOD-4` | Shipped | Typed stages, plugin registry, YAML presets, CLI model listing, and Studio selectors. |
| **Track 03** | [03-unified-training-and-open-corpus-cli.md](03-unified-training-and-open-corpus-cli.md) | `T-TRAIN-1` .. `T-TRAIN-4` | Shipped and qualified on GuitarSet | Shared training utilities and the `prepare-corpus`, `train`, and `eval-checkpoint` commands. |

## Previous development evidence

Qualify a candidate on the development set before running the reserved unseen-recording promotion gate. The GuitarSet blend at onset threshold 0.23 retained its fingering and sustain gains while onset F1 stayed below baseline. For a qualifying candidate, verify cohort independence, score the same recordings for the baseline and candidate, and collect blinded playability judgments. [Onset-threshold follow-up](03-unified-training-and-open-corpus-cli.md#kong-onset-threshold-follow-up) · [Holdout protocol](../training.md#unseen-recording-promotion-gate)

Linux image qualification passed on `8c430a7`. The packaged smoke check downloaded a valid FeedPak with 10 lead notes from the image built with locked ML dependencies. [Roadmap](../../ROADMAP.md#shipped-baseline-main)

---

## Non-Negotiable Repository Invariants (Read Before Every Session)

1. **Standalone Open-Source Scope (`scripts/check_public_scope.py`)**:
   - Every commit **must** pass `python scripts/check_public_scope.py` and `python scripts/ci_check.py` with **0 violations**. Never introduce proprietary game archive formats, game brand names, or online media downloaders.
2. **Zero Regression on Wire & Packaging Contracts**:
   - FeedPak v2 output (`manifest.yaml`, 1-indexed `"beats"`, `"noteName"`, `flatten_chord_notes()`, onset-relative `"bnv"`, `validate_package()`) and `chart_report.json` keys must remain 100% backward-compatible.
   - Keep `GuitarTabCRNN` (`src/models/crnn_contract.py`) intact and keep `src/cli.py --help` stdlib-only (zero heavy ML imports at parse time; verified by `tests/tooling/test_cli_optional_runtime.py` and `scripts/qualify_core_install.py`).
3. **3-Phase GPU Serialization**:
   - Never overlap PyTorch (`BS-Roformer-SW`, `Demucs`, `Stage-1`, `AudioFret`, `MuScriptor`, `YourMT3+`) with local LLM/VLM servers (`llama-server`, `NInfer`, `vLLM`). Always acquire `CrossProcessGPULock` (`src/utils/gpu_lock.py`) and release VRAM between phases.
4. **Full Local Gate Before Commit**:
   - Run `ruff check .`, `ruff format --check .`, `mypy src`, `pytest -n 4 --no-cov`, `pre-commit run --all-files`, and `python scripts/ci_check.py --full` before committing. Run `npm --prefix gui run lint`, `npm --prefix gui test -- --run`, and `npm --prefix gui run build` for the frontend gate.

---

## Original Implementation Session Prompts

### Session 1 — Track 01 (READMEs & Contributor Docs)
```text
Read AGENTS.md, docs/tasks/README.md, and docs/tasks/01-readme-and-docs-overhaul.md.
Execute T-DOC-1, T-DOC-2, and T-DOC-3 in order, run the full verification gates (including scripts/check_public_scope.py), and commit when 100% green.
```

### Session 2 — Track 02, Part A (`T-MOD-1` + `T-MOD-2`: Stage Registry & Monolith Split)
```text
Read AGENTS.md, docs/tasks/README.md, and docs/tasks/02-modular-pipeline-and-plugin-registry.md.
Execute T-MOD-1 (typed stage protocols + plugin registry) and T-MOD-2 (decompose song_workflow.py into src/pipeline/stages/ while keeping chart_song() and chart_report.json 100% backward-compatible). Run ruff, mypy src, pytest, and scripts/ci_check.py, then commit.
```

### Session 3 — Track 02, Part B (`T-MOD-3` + `T-MOD-4`: YAML Presets, CLI & Studio Selector)
```text
Read AGENTS.md, docs/tasks/README.md, and docs/tasks/02-modular-pipeline-and-plugin-registry.md.
Execute T-MOD-3 (YAML pipeline presets + CLI flags + list-models subcommand) and T-MOD-4 (FastAPI /api/pipeline/capabilities + GUI preset/model selector). Run backend and GUI verification suites to 100% green and commit.
```

### Session 4 — Track 03 (`T-TRAIN-1` .. `T-TRAIN-4`: Open Corpus Builder & Unified Training CLI)
```text
Read AGENTS.md, docs/tasks/README.md, and docs/tasks/03-unified-training-and-open-corpus-cli.md.
Execute T-TRAIN-1 through T-TRAIN-4 in order, extracting shared dataset/training abstractions into src/training/, adding prepare-corpus / train / eval-checkpoint CLI subcommands, and keeping existing scripts/finetune_*.py entrypoints working via thin wrappers. Verify ruff, mypy src, pytest, and scripts/ci_check.py, then commit.
```
