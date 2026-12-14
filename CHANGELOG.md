# Changelog

All notable changes to the FeedBack Chart Generation Pipeline are documented in this file.

## [0.1.0] - 2026-12-02

### Added
- Standalone open-source audio-to-tablature and `.feedpak` / MusicXML / GP5 chart generation pipeline (`feedback-chart-generation`).
- 6-stem (`BS-Roformer-SW` / `htdemucs_6s`) and stereo Lead/Rhythm guitar separation with phase-safe mono power spectra and hardware-looper FIR cancellation.
- Multi-model guitar & bass transcription stack (Stage-1 Kong/hFT, WiSE-FT AudioFret T5, MuScriptor-Large LoRA, YourMT3+, and GuitarTabCRNN) with Viterbi fretboard decoding and zero-VRAM `NeuralGuitarTechniqueHead`.
- Interactive React + FastAPI Chart Studio (`gui/src/ChartStudio.jsx`, `src/studio/chart_studio.py`) with multi-stem playback, note editing, grip inspection, and validated `.feedpak` / MusicXML export.
- Streaming long-audio (>10 min) splitter and batch workflow (`feedback-chart-generation chart-long`).
- Open-source model training, evaluation, and FeedPak dataset export tooling.
