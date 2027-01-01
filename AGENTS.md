# AGENTS.md

## Project Overview

FeedBack Chart Generation Pipeline — an independent, open-source async processing system and interactive web studio that separates stems (`BS-Roformer-SW` / `htdemucs_6s`) from user-supplied local audio files, transcribes guitar & bass tablature, and packages validated `.feedpak` containers alongside MusicXML and GP5 exports.

Active priorities and open qualification gates are tracked in `ROADMAP.md`, with architecture and workflow details in `docs/README.md`.

Prioritize improvements that transfer across songs and recordings. Base shared defaults on observable audio and arrangement evidence, keep song-specific edits with their chart, and verify transfer on unseen recordings before changing defaults.

## Public contributions

- Accept local recordings supplied with permission. Keep private libraries, media acquisition tools, workstation launchers, API credentials, model weights, lyrics and real chart data out of the repository and release archives. Use small synthetic fixtures for regressions.
- For a sync, compare the committed snapshots with `scripts/compare_shared.py`, review new modules separately and preserve public command names, dependency profiles and consent defaults. Stage the intended files before running `python scripts/check_public_scope.py` so new files are checked.
- Run `python scripts/check_distribution.py` and `python scripts/ci_check.py --full` for packaging changes. Verify a clean core install separately from the development environment. Document any hardware, service or playback checks that remain open.

## Dev Environment & Path Resolution

- **Python**: 3.11.15 — use `.venv\Scripts\python.exe` on Windows (`.venv/bin/python` on POSIX) for the main pipeline, `BS-Roformer-SW`, `MuScriptor`, `YourMT3+`, DSP refiner, and tests. For TART inference/fine-tuning inside `scratch/tart-trial/env`, **always set `USE_TF=0`** to prevent Keras 3 / `transformers` import collisions.
- **Centralized Paths (`src/config.py`)**: Never hardcode user directories or drive letters (`C:\Users\...`, `E:\AI\...`, `C:\AI\...`) in tracked files. Always import `resolve_models_dir()`, `resolve_model_search_dirs()`, or `resolve_llama_server_executable()` from `src.config` (configurable via `.env` / `MODELS_DIR`).
- **Native Inference Only**: Do NOT reference or use LLM Studio / LM Studio. Use native inference runners (`llama-server`, `NInfer`, `vLLM`, or containerized endpoints).

## Commands

| Command | Description |
|---|---|
| `make test` | Parallel unit & contract suite (`pytest -n 4 --no-cov`) |
| `make test-fast` | Quiet parallel test run (`-q`) |
| `make lint` | `ruff check .` and `ruff format --check .` |
| `make typecheck` | `mypy src` type-checking gate |
| `make gui-check` | Frontend lint, Vitest unit tests, and Vite build in `gui/` |
| `make ci` | Full delivery gate (`lint` + `typecheck` + `test` + `smoke` + `gui-check`) |
| `feedback-chart-generation doctor` | Report Python, tool, and checkpoint readiness |
| `make run-gui` | Start FastAPI backend (port 8000) + Vite Studio dev server (port 5173) |

## Code Style & Testing

- **Python 3.11**, `from __future__ import annotations` at top of every file, strict type hints, Google-style docstrings on public functions/classes, 88-char line length (`ruff` + `ruff-format`), no inline comments unless requested.
- **Pydantic v2**: Use `model_config = ConfigDict(json_schema_extra=...)`; inspect `Model.model_fields` before writing tests.
- **PowerShell**: Do not use `&&`; chain with `;` or `if ($?) { ... }`, and place multi-line Python scripts in scratch `.py` files rather than `python -c`.
- **DSP Thresholds**: Measure actual synthetic fixture feature values (`attack_rise_db`, `flux_ratio`, `hf_drop`) before tuning thresholds.
- **Local Verification Rule**: Always run `pytest` and `pre-commit run --all-files` locally to 100% green before committing. Never commit binary audio, `.feedpak`, or model weights.

## Specialist Architecture & Export Invariants (V10)

- **GPU scheduling**. Acquire the shared GPU lock before inference. Run transcription, local review and any second opinion sequentially. Release models and VRAM between phases. Stop only processes started by the current run and await shutdown before releasing the lock. Keep [Stem Fission Large](docs/stem-fission.md) opt-in and isolated from the main environment.
- **Chart review**. When asked to review a chart, use [Frontier chart review](skills/frontier-chart-review/SKILL.md) in the current session by default. Honour local-only, combined and skip-review choices. Preserve the CLI defaults. External submission requires an explicitly selected provider. Leave a generated packet pending until a reviewer compares the recording and the chart and [records a receipt](docs/frontier-review.md) for the final bytes.
- **Listening checks**. Confirm the recording version, count-in, tuning and arrangement. Compare attacks against the mix and available stems at the start, middle, end and around cuts. Check repicks against swells, preserve held notes through handoffs and verify the return to a quiet part. Treat timing reports as leads for listening. Report missing evidence and playtesting separately.
- **Studio recovery**. Preserve drafts and undo/redo on reload. Validate owner, source, arrangement and tuning before restoring a snapshot. Preview repeat edits and apply only the selected matches. Reconnect to existing jobs by submission ID. Verify recovered outputs and keep incomplete attempts separate.
- **Training and reuse**. Keep evaluation identities out of training, respect frozen splits and mask unknown labels. Verify audio, model, runtime and output identities before reusing a result. Resume only matching checkpoints with the required optimiser and random state. See [training](docs/training.md).
- **Experimental V10 Defaults**: `BS-Roformer-SW` → `lead_rhythm_separator.py` (`auto`) → fine-tuned Kong Stage-1 (`onset=0.21, frame=0.14`, `onset_shift_sec=0.0`) + WiSE-FT `alpha=0.70` `AudioFret` (never promote unblended `alpha=1.00`) + role-aware `MuScriptor-Large v3_1200` LoRA corroborator (`YourMT3+` fallback) → `lead_tab_refiner.py` + `NeuralGuitarTechniqueHead`. Verify SHA-256 audio/weight/MIDI cache digests before reusing cached outputs.
- **Long Audio (>10 min)**: Always route `>10 min` recordings through `scripts/chart_long_audio.py` (`feedback-chart-generation chart-long`), never directly into `scripts/chart_song.py`.
- **Training Guardrails**: Enforce the 2D CQT lag gate (`|lag| <= 35 ms`, `z >= 2.2`), mask Rhythm-only notes (`mask_roll = 0`), train Kong CRNN in FP32+TF32 (never `bf16` AMP on BiGRUs), and train `hFT-Transformer` with `gradient_checkpointing=True, chunk_microbatch=4, bf16, lr <= 2.5e-5`.
- **Audio, Wire & Packaging Invariants**:
  - Use phase-safe stereo power spectra (`prepare_phase_safe_mono_wav()`); guard vibrato merging to monophonic decaying notes (`cluster_size == 1, atk < 0.8 dB`).
  - Preserve caller-supplied fused stems in `separate_lead_rhythm_guitar_stem()`, acoustic monotonicity bounds in `score_lead_role()`, and persistent CQT support in `detect_tuning_and_capo_from_audio()`.
  - Consumers of FeedPak arrangements must call `flatten_chord_notes()` (`src/models/chord_events.py`). Always emit 1-indexed `"beats"` (`build_beat_grid()`) and `"noteName"`.
  - Finalize playable sustains and bend curves (`bnv`) once before shared export, clamp short sustains against subsequent same-string attacks in `serialize_feedback_arrangement_notes()`, and write `.feedpak` archives via `_NoAliasSafeDumper` + `validate_package()` (`MAX_DOCUMENT_BYTES = 64 MiB`).
  - Keep legacy `GuitarTabCRNN` (`src/models/crnn_contract.py`) intact.
  - Preserve pickups and compound meters. Reopen exports and check attack, release, bend and slide changes in GP5 and MusicXML conversion reports. Keep the editable FeedPak and distinguish format validation from musical review.
