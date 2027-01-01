# Changelog

## Unreleased

- Restore Studio history on reload, save named snapshots and preview fingering edits across selected repeats.
- Preserve pickups and compound meter, compare exported timing and techniques with source events, and flag possible timing drift during review.
- Check separator and transcription inputs before cache reuse. Add optional Stem Fission Large companion tracks and correct word alignment.
- Verify recovered Studio output and improve cancellation, training recovery and validation memory use.
- Update the review guides and refresh the Python and Studio dependency locks.

- Share bass and guitar tuning calculations and reject invalid string indices before Studio export.
- Require matching state and best checkpoint files when resuming Stage 1, AudioFret or MuScriptor LoRA training.

- Preserve bass tunings and GP5 chord techniques, check decoded upload duration, and defer library copies until requested reviews clear the package.
- Protect training window boundaries, seed waveform augmentation and save technique checkpoints atomically.

- Keep exact 70 BPM grids intact, validate chord references and four-string bass offsets, and preserve GP5 timing.
- Check long recording coverage, decoder output, resumable parts, report identity and Frontier receipts. Regenerate older part manifests in a fresh work directory.
- Recover Studio uploads by owner and request ID, drain interrupted reads and closes, and retain draft history.
- Add a session-first Frontier review skill, optional provider submission and a review receipt command.
- Add optional bass reattack analysis, grip diagnostics and cross-field checks for training audio shared between splits.
- Refresh the Python and Studio locks and add a read-only shared-file comparison.


All notable changes to the FeedBack Chart Generation Pipeline are documented in this file.

## [0.1.0] - 2026-12-02

### Added
- Standalone open-source audio-to-tablature and `.feedpak` / MusicXML / GP5 chart generation pipeline (`feedback-chart-generation`).
- 6-stem (`BS-Roformer-SW` / `htdemucs_6s`) and stereo Lead/Rhythm guitar separation with phase-safe mono power spectra and hardware-looper FIR cancellation.
- Multi-model guitar & bass transcription stack (Stage-1 Kong/hFT, WiSE-FT AudioFret T5, MuScriptor-Large LoRA, YourMT3+, and GuitarTabCRNN) with Viterbi fretboard decoding and zero-VRAM `NeuralGuitarTechniqueHead`.
- Interactive React + FastAPI Chart Studio (`gui/src/ChartStudio.jsx`, `src/studio/chart_studio.py`) with multi-stem playback, note editing, grip inspection, and validated `.feedpak` / MusicXML export.
- Streaming long-audio (>10 min) splitter and batch workflow (`feedback-chart-generation chart-long`).
- Open-source model training, evaluation, and FeedPak dataset export tooling.
