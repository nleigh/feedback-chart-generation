# Track 02 — Modular Pipeline Architecture, Stage Registry & YAML Presets

**Goal:** Refactor the 2,066-line `src/pipeline/song_workflow.py` monolith and dual legacy/specialist pipeline split into a clean, pluggable stage-and-model registry driven by typed Python `Protocol` contracts and declarative YAML presets — making it trivial to swap models, add new stages, or register external/private adapters without modifying core pipeline files.

---

## Task `T-MOD-1`: Typed Stage Protocols & Pluggable Component Registry

- **Read First:**
  1. `src/pipeline/stage_graph.py` (all 84 lines)
  2. `src/pipeline/song_workflow.py` (lines 596–788 — `chart_song` signature and parameters)
  3. `src/pipeline/chart_options.py`
  4. `src/models/chart.py` and `src/models/chord_events.py`
- **Problem Diagnosis:**
  - Model backends (`roformer`, `demucs`, `tart`, `muscriptor_lora`, `yourmt3`, `guitar_tab_crnn`) and exporters (`feedpak`, `musicxml`, `gp5`) are selected via hardcoded `if/elif` branches scattered across `song_workflow.py`, `orchestrator.py`, `specialist_service.py`, and `chart_song_cli.py`.
  - External packages or local operator plugins cannot register an additional ingestor, model backend, or exporter without editing tracked core files.
- **Implementation Spec:**
  1. Create `src/pipeline/contracts.py` (`from __future__ import annotations`, strict `mypy` typing, stdlib + lightweight types only so importing contracts never loads `torch`):
     - Dataclasses for stage I/O: `AudioInput`, `StemBundle`, `NoteEvent`, `TranscriptionDraft`, `RefinedArrangementBundle`, `ExportArtifact`, and `PipelineConfig`.
     - `@runtime_checkable` `Protocol` interfaces:
       - `AudioIngestor` (`name: str`, `supported_extensions: tuple[str, ...]`, `prepare(source: Path, work_dir: Path) -> AudioInput`)
       - `StemSeparator` (`name: str`, `separate(audio: AudioInput, work_dir: Path) -> StemBundle`)
       - `PitchTranscriber` (`name: str`, `transcribe(stems: StemBundle, work_dir: Path, config: PipelineConfig) -> TranscriptionDraft`)
       - `NoteCorroborator` (`name: str`, `corroborate(stems: StemBundle, draft: TranscriptionDraft, work_dir: Path) -> TranscriptionDraft`)
       - `FretboardDecoder` (`name: str`, `decode(draft: TranscriptionDraft, stems: StemBundle, work_dir: Path, config: PipelineConfig) -> list[dict[str, Any]]`)
       - `TechniqueClassifier` (`name: str`, `classify(notes: list[dict[str, Any]], stems: StemBundle) -> list[dict[str, Any]]`)
       - `ChartExporter` (`name: str`, `export(bundle: RefinedArrangementBundle, output_dir: Path, config: PipelineConfig) -> ExportArtifact`)
  2. Create `src/pipeline/registry.py`:
     - `PipelineRegistry` singleton + isolated instance support (for unit tests) with `register_ingestor`, `register_separator`, `register_pitch_transcriber`, `register_corroborator`, `register_fret_decoder`, `register_technique_classifier`, `register_exporter`, and `discover_entrypoints(group="feedback_chart_generation.plugins")`.
     - Lazy factory registration (`register_separator("bs_roformer", factory_fn, description=...)`) so listing registered plugins never imports `torch` or `demucs`!
     - `describe_capabilities() -> dict[str, list[dict[str, Any]]]` returning registered backend IDs, descriptions, and whether local checkpoints/dependencies are currently available.
- **Verification & Acceptance:**
  - Add `tests/pipeline/test_registry.py` verifying:
    1. Registering and resolving a custom dummy `PitchTranscriber` and `ChartExporter` in an isolated registry.
    2. Entry-point plugin discovery (`importlib.metadata.entry_points`) with graceful error isolation.
    3. Importing `src.pipeline.contracts` and `src.pipeline.registry` does **not** import `torch` in `sys.modules`.
  - `mypy src` = `0` issues.

---

## Task `T-MOD-2`: Decompose `song_workflow.py` (2,066 Lines) into Modular Stage Runners

- **Read First:**
  1. `src/pipeline/song_workflow.py` (lines 1–2066, especially `_chart_song_locked` at lines 788–2066)
  2. `src/pipeline/stage_graph.py`
  3. `tests/pipeline/test_song_workflow_grips.py`, `tests/pipeline/test_specialist_service.py`, `tests/studio/test_chart_studio.py`
- **Problem Diagnosis:**
  - `_chart_song_locked()` in `src/pipeline/song_workflow.py` is a **1,278-line single function** with ~65 local variables handling audio resampling, stem separation, Lead/Rhythm role isolation, looper FIR cancellation, Stage-1/AudioFret/MuScriptor/YourMT3+ execution, Viterbi refinement, loop-build intro transcription, bass/drums/piano/karaoke companion arrangements, 3-phase GPU serialization + VLM QA, and FeedPak/MusicXML serialization.
  - Because stages share implicit local variables instead of explicit typed context, unit-testing or replacing one stage in isolation is unnecessarily difficult.
- **Implementation Spec:**
  1. Create `src/pipeline/stages/` with focused, cohesive modules (`< 350` lines each):
     - `src/pipeline/stages/ingest.py` — 44.1 kHz stereo normalization, `ensure_phase_a_work_dir_identity()`, cover art & media tag extraction.
     - `src/pipeline/stages/separation.py` — Built-in `bs_roformer`, `htdemucs_6s`, and `none` `StemSeparator` adapters + misrouted guitar fusion (`fuse_misrouted_guitar_stem_files`), stereo Lead/Rhythm separation, and Toeplitz FIR looper cancellation.
     - `src/pipeline/stages/transcription.py` — Built-in `PitchTranscriber` (`tart` Kong/hFT, `muscriptor_lora`, `guitar_tab_crnn`) and `NoteCorroborator` (`muscriptor`, `yourmt3`, `off`) adapters with SHA-256 cache verification.
     - `src/pipeline/stages/refinement.py` — `FretboardDecoder` (`audiofret_viterbi`, `viterbi_only`) + `TechniqueClassifier` (`neural_mlp`, `dsp_rules`) + tuning/capo detection and `finalize_arrangement_notes()`.
     - `src/pipeline/stages/arrangements.py` — Beat/odd-meter tracking, section segmentation, loop-build intro, Bass, Spotlight/Vocal melody modes, Drums/Piano/Karaoke enrichments, and 5-level Dynamic Difficulty.
     - `src/pipeline/stages/qa_review.py` — Explicit Phase-A VRAM release (`gc.collect(); torch.cuda.empty_cache()`, `unload_yourmt3_model()`), Phase-B local VLM review, Phase-C Jury tie-break, and Frontier QA packet builder.
     - `src/pipeline/stages/export.py` — Built-in `ChartExporter` plugins: `feedpak` (`write_validated_feedpak`), `musicxml` (`export_musicxml`), and `gp5` (`export_gp5`), plus `listen.html` studio preview.
  2. Refactor `src/pipeline/song_workflow.py` (`< 350` lines) to assemble and run these stages via `PipelineRegistry` while **preserving the exact `chart_song(...)` function signature, all re-exported helper symbols (`resolve_qa_mode`, `build_frontier_qa_packet`, `discover_cover_artwork`, etc.), all `progress_callback` stage names, and every key in `chart_report.json`**.
- **Verification & Acceptance:**
  - All existing tests in `tests/pipeline/`, `tests/studio/`, and `tests/ml/` pass with zero regressions.
  - Add `tests/pipeline/test_modular_stage_swap.py` proving a caller can register a custom mock `PitchTranscriber` and custom `ChartExporter` and run `chart_song()` end-to-end on a 2-second synthetic WAV without any GPU checkpoints installed.

---

## Task `T-MOD-3`: YAML Pipeline Presets, CLI Model Overrides & `list-models` Subcommand

- **Read First:**
  1. `src/cli.py`
  2. `src/pipeline/chart_song_cli.py`
  3. `src/pipeline/orchestrator.py`
  4. `tests/tooling/test_cli_optional_runtime.py` and `scripts/qualify_core_install.py`
- **Problem Diagnosis:**
  - `chart_song_cli.py` exposes ~35 individual flags, making common configurations ("fast draft without corroborator", "CPU/low-VRAM mode", "studio full-band export with GP5") tedious to invoke and hard to version-control.
- **Implementation Spec:**
  1. Create `src/pipeline/preset_loader.py` (Pydantic v2 `PipelinePresetConfig` with `ConfigDict(extra="forbid")`) and ship built-in presets under `configs/pipelines/`:
     - `default.yaml` — Verified V10 specialist defaults (`bs_roformer` -> `tart` + `audiofret` + `muscriptor` -> `feedpak` + `musicxml`).
     - `fast.yaml` — Single-pass separator + Stage-1 + Viterbi decoding (`corroborator: off`, `qa_mode: none`) for rapid iteration.
     - `low_vram.yaml` — 8 GB GPU / MPS / CPU-friendly chunk sizes, `htdemucs_6s` or `none`, no secondary LLM QA.
     - `full_band.yaml` — Enables `drums: auto`, `piano_arrangement: auto`, `karaoke: auto`, and `exporters: [feedpak, musicxml, gp5]`.
  2. Add `--preset {default,fast,low_vram,full_band}`, `--pipeline-config <path.yaml>`, and `--exporters feedpak,musicxml,gp5` to `chart` and `chart-long` (explicit CLI flags override preset values).
  3. Add `feedback-chart-generation list-models` subcommand in `src/cli.py` (stdlib-fast when `--json` or table output is requested) printing all registered stage plugins and checkpoint readiness.
- **Verification & Acceptance:**
  - Unit tests for YAML preset loading, unknown-field rejection (`ValidationError`), CLI flag precedence over preset defaults, and `feedback-chart-generation list-models`.
  - `scripts/qualify_core_install.py` continues to pass in a minimal core-only environment.

---

## Task `T-MOD-4`: Expose Pipeline Presets & Swappable Stage Selectors in FastAPI & GUI

- **Read First:**
  1. `src/api/server.py` (`/api/process` and job models)
  2. `src/pipeline/specialist_service.py`
  3. `gui/src/components/FileDropzone.jsx`, `gui/src/App.jsx`, and `gui/src/components/FileDropzone.test.jsx`
- **Problem Diagnosis:**
  - The web UI currently only exposes `qaMode`, `melodyMode`, and `compactGrips` — users cannot pick a pipeline preset (`default`, `fast`, `low_vram`, `full_band`), choose separator/transcriber backends, or toggle `.gp5` export from the browser.
- **Implementation Spec:**
  1. Add `GET /api/pipeline/capabilities` in `src/api/server.py` returning available presets, registered stage backends, and installed checkpoint status from `PipelineRegistry.describe_capabilities()`.
  2. Accept optional `preset` (`default` by default) and stage overrides (`separator`, `corroborator`, `exporters`) on `POST /api/process`, forwarding them cleanly through `JobState` and `process_specialist_source()`.
  3. Add a clean, collapsible **"Pipeline Preset & Models"** section in `gui/src/components/FileDropzone.jsx` (defaulting to `Default (Studio Quality)` so casual users aren't overwhelmed, while power users can pick a preset or swap individual stages).
- **Verification & Acceptance:**
  - Backend tests in `tests/api/test_server.py` and Vitest tests in `gui/src/components/FileDropzone.test.jsx` pass.
  - `npm --prefix gui run lint && npm --prefix gui test -- --run && npm --prefix gui run build` passes.
