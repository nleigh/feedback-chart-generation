# Track 01 — README Overhaul, Studio Guide & Extension Documentation

**Goal:** Transform the repository's top-level and sub-package documentation from internal V10 engineering notes and stock template boilerplate into clear, welcoming open-source documentation covering quickstart usage, hardware/checkpoint tiers, Chart Studio workflows, model swapping, and custom training.

---

## Task `T-DOC-1`: Rewrite Root `README.md` for Open-Source Onboarding

- **Read First:**
  1. `README.md` (all lines)
  2. `src/cli.py` (lines 1–160 — actual subcommands and flags)
  3. `src/pipeline/chart_song_cli.py` (all lines — specialist `chart` options)
  4. `src/utils/model_bootstrap.py` (lines 20–105 — `MODEL_SPECS` IDs, sizes, and `core` vs. `optional` profiles)
  5. `src/utils/device.py` (VRAM tiers and `cuda` / `mps` / `cpu` support)
  6. `docs/security-and-rights.md`
- **Problem Diagnosis:**
  - `README.md` currently opens with dense internal implementation identifiers (`preserve_loop_build_intro=True`, `WiSE-FT (α=0.70)`, `NeuralGuitarTechniqueHead`) before showing newcomers what inputs are accepted, what outputs are produced, or which checkpoints/hardware are actually required to get started.
  - Users cannot tell at a glance what works in a minimal install vs. CPU/MPS vs. 8 GB / 16 GB / 24 GB+ CUDA GPUs.
- **Implementation Spec:**
  1. Keep the **Scope & Independence Notice** callout near the top (no proprietary archive formats, extractors, builders, or media downloaders; local user-supplied audio only).
  2. Add a concise **Mermaid pipeline diagram** (`Local Audio (.wav/.mp3/.flac/.ogg/.m4a) -> Stem & Role Separation -> Pitch Detection + Fretboard Decoding -> Viterbi & Technique Refinement -> Optional Multimodal QA -> Interactive Chart Studio -> .feedpak + MusicXML 4.0 + .gp5`).
  3. Add an **Input / Output Matrix** table clearly listing supported input audio formats, long-audio tracklists/`.cue` sheets, and exported artifacts (`.feedpak` v2, MusicXML 4.0, Guitar Pro `.gp5`, separated stems, `chart_report.json`).
  4. Add a **Hardware & Model Profile Matrix** (`Core Validator Only`, `CPU / Apple Silicon MPS`, `8–12 GB GPU`, `16–24+ GB GPU`) mapping to `uv sync` extras and `feedback-chart-generation setup-models` profiles.
  5. Organize copy-pasteable quickstarts into four clear subsections:
     - **Single-Song & Long-Audio Charting** (`chart`, `chart-long`)
     - **Interactive Web Chart Studio** (`make run-gui` and single-port `feedback-chart-generation studio`)
     - **Swapping Models & Separators** (`--separator`, `--stage1-backend`, `--corroborator`, `--qa-mode`)
     - **Training on Open Datasets** (linking to `docs/training.md` and `docs/extending-models-and-stages.md`)
- **Verification & Acceptance:**
  - Every CLI flag and subcommand shown in `README.md` matches `--help` output of `feedback-chart-generation`.
  - All relative markdown links resolve to existing files in the repo.
  - `python scripts/check_public_scope.py` exits `0`.

---

## Task `T-DOC-2`: Replace Vite Boilerplate in `gui/README.md` & Fix `test_data/README.md`

- **Read First:**
  1. `gui/README.md` (lines 1–16 — currently stock `# React + Vite` create-vite template)
  2. `gui/package.json` (scripts and dependencies)
  3. `gui/src/App.jsx`, `gui/src/ChartStudio.jsx`, `gui/src/components/InteractiveTabCanvas.jsx`, `gui/src/audio/StemMixer.js`
  4. `src/studio/chart_studio.py` and `src/api/server.py` (`/api/studio/*` and `/api/process` endpoints)
  5. `test_data/README.md` and `test_data/golden_corpus_manifest.json`
- **Problem Diagnosis:**
  1. `gui/README.md` was never updated after scaffolding Vite — it still explains `@vitejs/plugin-react` and the React Compiler instead of Chart Studio.
  2. `test_data/README.md:17` instructs users to run `python scripts/fetch_golden_corpus.py`, which does not exist in the repository.
- **Implementation Spec:**
  1. Rewrite `gui/README.md` to cover:
     - **Overview**: Pipeline job submission UI (`App.jsx`, `FileDropzone.jsx`, `PipelineVisualizer.jsx`) and Interactive Chart Studio (`ChartStudio.jsx`, `InteractiveTabCanvas.jsx`, `TrainingDashboard.jsx`).
     - **Studio Capabilities**: WebAudio `StemMixer` (`guitar`, `bass`, `drums`, `vocals`, minus-one backing), note click/drag editing, pitch-locked string/fret revoicing, layer badges (`R·`, `B·`, `V·`), grip playability checks, capo/bend curve preservation, and validated `.feedpak` + `.musicxml` export.
     - **Development & Build Commands**: `npm ci`, `npm run dev` (Vite dev proxy to FastAPI port `8000`), `npm run lint`, `npm test -- --run`, `npm run build`, and single-port production serving via `feedback-chart-generation studio`.
     - **API Integration**: How `VITE_API_BASE` and bearer token auth (`feedbackApiToken` in `localStorage` when `API_AUTH_REQUIRED=true`) work.
  2. Update `test_data/README.md` so it accurately describes `golden_corpus_manifest.json` schema validation and deterministic synthetic test fixture generation (`tests/fixtures/synthetic_bench.py` and `tmp_path` fixtures), removing the dead `scripts/fetch_golden_corpus.py` command.
- **Verification & Acceptance:**
  - `npm --prefix gui run lint && npm --prefix gui test -- --run && npm --prefix gui run build` passes.
  - `python scripts/check_public_scope.py` exits `0`.

---

## Task `T-DOC-3`: Author `docs/extending-models-and-stages.md` & Cross-Link `docs/README.md`

- **Read First:**
  1. `docs/README.md`, `docs/architecture.md`, `docs/models-and-qa.md`, `docs/packaging-and-formats.md`
  2. `src/models/chord_events.py`, `src/formatting/chart_serializer.py`, `src/packaging/validation.py`
  3. `docs/tasks/02-modular-pipeline-and-plugin-registry.md` (so documented extension contracts align with Track 02)
- **Problem Diagnosis:**
  - Contributors who want to plug in a new stem separator (e.g., Mel-Band RoFormer), an alternative pitch transcriber, a custom fretboard decoder, or a new export format currently have to reverse-engineer `song_workflow.py` and `lead_tab_refiner.py`.
- **Implementation Spec:**
  1. Create `docs/extending-models-and-stages.md` documenting:
     - Canonical intermediate data structures: PCM float32 audio stems (`44.1 kHz` / `16 kHz`), note event dicts (`t`, `d`, `string` 0–5 low-to-high, capo-relative `fret` 0–24, `midi`, `techniques`, `bend_points`), beat grid (`1`-indexed `measure`), and `Section` dicts.
     - Step-by-step guide for adding: (a) a custom `StemSeparator`, (b) a `PitchTranscriber` / `Corroborator`, (c) a `FretboardDecoder` or `TechniqueClassifier`, and (d) a `ChartExporter`.
     - Checksum & caching rules: why new model checkpoints must include SHA-256 weight digests in cache keys and `ModelProvenance` manifest entries.
  2. Link `extending-models-and-stages.md` and `tasks/README.md` from `docs/README.md`.
- **Verification & Acceptance:**
  - `ruff check .`, `python scripts/check_public_scope.py`, and `python scripts/ci_check.py` pass cleanly.
