# Documentation Index

Welcome to the **FeedBack Chart Generation Pipeline** documentation.

**[Detailed task register](tasks/README.md)** · [Phases 11–17](../ROADMAP.md#delivery-plan--14-december-2026) · [Release evidence](production-readiness.md)

## Core Guides

- **[First Chart](first-chart.md)** — Generate a demo FeedPak, edit it in Studio on a CPU, and transcribe demo audio with a public checkpoint.
- **[Getting Started & Configuration](getting-started.md)** — Python 3.11 setup, `uv` dependency profiles (`core`, `runtime`, `ml`, `gemma`, `dev`), `.env` model path resolution, and Docker deployment.
- **[Architecture Overview](architecture.md)** — End-to-end system design across the FastAPI job orchestrator, V10 specialist audio-to-tab workflow, cross-process GPU serialization, and React Chart Studio.
- **[CLI & Interactive Chart Studio](cli-and-studio.md)** — Unified `feedback-chart-generation` subcommands (`chart`, `chart-long`, `serve`, `studio`, `setup-models`, `doctor`, `validate`), hardware-looper & vocal melody modes, long-recording splitting (`>10 min`), and interactive web editing.
- **[Models & Multimodal QA](models-and-qa.md)** — Specialist transcription stack (`BS-Roformer-SW`, Kong Stage-1, WiSE-FT `AudioFret`, `MuScriptor-Large` LoRA, `YourMT3+`, `hFT-Transformer`), legacy CRNN contract, and optional local/frontier QA passes.
- **[Packaging & Export Formats](packaging-and-formats.md)** — FeedPak v2 archive specification, `flatten_chord_notes()` and `build_beat_grid()` wire contracts, Dynamic Difficulty, MusicXML 4.0, and GP5 exports.
- **[Dataset Building & Model Training](training.md)** — Dataset downloads, training targets, and the held-out promotion gate. Follow the [GuitarSet walkthrough](guitarset-walkthrough.md) for a complete run.
- **[Extending Models & Stages](extending-models-and-stages.md)** — Add a separator, transcriber, fretboard decoder, technique head, or exporter using the existing data and validation contracts.
- **[Testing & Quality Gates](testing.md)** — Unit, contract, frontend (`gui/`), installed-wheel distribution, and hardware integration test suites.
- **[Security, Public Scope & Acceptable Use](security-and-rights.md)** — Archive staging containment, API controls, standalone open-source scope, and input rights policy.
- **[FeedPak Dataset Export Status](feedpak_dataset_export.md)** — Why direct `.feedpak`-to-HDF5 training export is intentionally disabled in favor of verified ground-truth datasets.
- **[Agent Task Playbooks](tasks/README.md)** — Self-contained session specs for the README/docs overhaul (`Track 01`), modular stage/model plugin registry (`Track 02`), unified open-corpus training CLI (`Track 03`), and Post-TART 2025–2026 research roadmap (`Track 04`).

## Review and maintenance

- [Session and API review](frontier-review.md)
- [Comparing releases and testing a port](portable-updates.md)
