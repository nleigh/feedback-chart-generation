# Architecture Overview

The repository combines an asynchronous job API, a specialist multi-stage guitar/bass transcription workflow, and a browser-based collaborative tablature studio.

```mermaid
flowchart LR
    Input["User Local Audio (.mp3/.wav/.flac)"] --> Sep["Stem & Role Separation<br/>(BS-Roformer-SW / Demucs + Azimuth)"]
    Sep --> Loop["Looper FIR Cancellation<br/>& Intro Build Extraction"]
    Loop --> Trans["Stage-1 Pitch + AudioFret<br/>+ MuScriptor Corroboration"]
    Trans --> Refine["DSP & Viterbi Refiner<br/>+ Neural Technique Head"]
    Refine --> QA["Optional Multimodal QA<br/>(Phase B/C Serialized)"]
    QA --> Studio["Interactive Chart Studio<br/>& FeedPak Validator"]
    Studio --> Out["Validated .feedpak +<br/>MusicXML / GP5"]
```

## Core Subsystems

### 1. Configuration & Portable Path Resolution (`src/config.py`)
All external model directories, `llama-server` binaries, and GPU lock paths resolve centrally through `src/config.py`. Environment variables (`MODELS_DIR`, `RS_MODELS_DIR`, `AI_TOOLS_DIR`, `LLAMA_SERVER_BIN`, `LLM_MODEL_PATH`) and `.env` take priority, falling back to conventional local/container mounts and platform user cache directories (`~/.cache/feedback-chart-generation/models`). `src/config.py` uses only the Python standard library so minimal core wheels import cleanly without ML dependencies.

### 2. Audio Pre-Processing & Separation (`src/audio/`)
- **6-Stem Separation & Misrouting Recovery**: `src/audio/multimodal_stem_fusion.py` runs `BS-Roformer-SW` (preferred) or `htdemucs_6s`, uses phase-safe stereo power spectra (`prepare_phase_safe_mono_wav()`) so out-of-phase double-tracked guitars (`L ≈ -R`) never cancel, and recovers warm clean guitar misrouted into `piano`/`other`/`vocals` stems.
- **Lead/Rhythm Isolation & Looper Cancellation**: `src/audio/lead_rhythm_separator.py` separates stereo guitar roles and scores Lead likelihood, while `cancel_exact_hardware_loop(..., preserve_loop_build_intro=True)` attenuates repeating hardware-looper beds while retaining intro build cycles.
- **Long-Audio Streaming Splitter**: `src/audio/long_audio_splitter.py` splits recordings longer than 10 minutes via streaming `ffprobe`/`ffmpeg` using chapters, tracklists, `.cue` files, silence gaps, or fixed 4–8 minute windows.

### 3. Transcription, Refinement & Arrangement (`src/ml/`, `src/pipeline/song_workflow.py`)
- **Phase A (PyTorch Specialist Stack)**: Runs fine-tuned Kong Stage-1 CRNN + WiSE-FT (`alpha=0.70`) `AudioFret` T5 string/fret decoding corroborated by role-aware `MuScriptor-Large` LoRA (or `YourMT3+` fallback), followed by `src/ml/lead_tab_refiner.py` (Viterbi fretboard decoding, delay de-echo, octave-ghost suppression, vibrato splinter merging) and `NeuralGuitarTechniqueHead`.
- **Multi-Arrangement & Adaptive Melody**: `src/ml/chart_arrangement_enhancer.py` and `song_workflow.py` assemble Lead, Looper Rhythm/Bass Build, Bass Guitar (`src/ml/bass_transcriber.py`), optional `Lead + Keyboard Chords (Preview)`, auto-segmented song sections, minus-one backing stems, per-section tones, and 5-level Dynamic Difficulty.
- **Strict 3-Phase GPU Serialization**: `GPUWorker` and `CrossProcessGPULock` (`src/utils/gpu_lock.py`) prevent concurrent GPU contention across PyTorch (Phase A), `llama-server` Gemma QA (Phase B), and Vision Jury tie-breaking (Phase C).

### 4. API, Packaging & Interactive Chart Studio (`src/api/`, `src/studio/`, `gui/`)
- **FastAPI Server (`src/api/server.py`, `src/api/runner.py`)**: Serves owner-scoped job submission, WebSocket progress streams, `/healthz` and `/readyz` probes, and `/api/studio/*` editing endpoints.
- **Interactive Chart Studio (`src/studio/chart_studio.py`, `gui/src/ChartStudio.jsx`)**: Provides synchronized multi-stem playback, click/drag note editing, pitch-locked string/fret revoicing, grip playability auditing, capo/bend round-trip preservation, and validated `.feedpak` export.
- **Validated Packaging (`src/packaging/`)**: Every `.feedpak` output passes `validate_package()` and `validate_string_intervals()` before atomic publication.
