# Models & Multimodal QA

## Specialist V10 Audio-to-Tab Stack

When specialist checkpoints are present under `MODELS_DIR` (see `feedback-chart-generation doctor`), `src/pipeline/song_workflow.py` can run the experimental V10 stack:

1. **6-Stem Separation**: `BS-Roformer-SW` (`guitar-separation/bs-roformer/BS-Roformer-SW.ckpt`), with automatic non-percussion stem fusion when clean neck-pickup guitar is misrouted into `piano`/`other`/`vocals`, and `htdemucs_6s` fallback.
2. **Stereo Lead/Rhythm Role Separation**: `src/audio/lead_rhythm_separator.py` paired with `tart-finetuned/lead_rhythm_role.json` (preserving acoustic monotonicity bounds and caller-supplied fused stems).
3. **Primary Pitch & String/Fret Transcription**:
   - **Stage-1 Pitch**: Fine-tuned Kong CRNN (`tart-finetuned/stage1/best_stage1_wise.pth`, calibrated `onset=0.21, frame=0.14`, `onset_shift_sec=0.0`). A drop-in PyTorch port of Sony's ISMIR 2023 `hFT-Transformer` (`src/ml/stage1_hft.py`) is also available for research and fine-tuning.
   - **Stage-3 Fretting**: WiSE-FT `alpha=0.70` `AudioFret` T5 (`tart-finetuned/audiofret/audiofret_wise70.pt`) with pitch-locked `V3ConstrainedProcessor` decoding.
4. **Role-Aware Corroboration**: `MuScriptor-Large v3_1200` LoRA (`muscriptor-finetuned/v3_1200/model.safetensors`, Program `29` on centered/unison stems, Programs `26+29` on stereo-isolated stems), with `YourMT3+` (`src/ml/yourmt3_transcriber.py`) fallback.
5. **DSP & Viterbi Fretboard Refinement**: `src/ml/lead_tab_refiner.py` + zero-VRAM `NeuralGuitarTechniqueHead` (`tart-finetuned/technique_head.json`) for hammer-ons, pull-offs, slides, bends, palm mutes, and monophonic vibrato merging.

For an alternative bass, drum and vocal separation, configure the optional
[Stem Fission Large worker](stem-fission.md). Guitar still comes from the
six-stem separator. The automatic selection does not invoke the worker.

Before reusing a cached run, compare the recording, decoded samples,
checkpoint and configuration digests, the runtime version and each output
digest. For a verified MuScriptor run with uvx, set `MUSCRIPTOR_UVX_VERSION`
to the exact installed release in `X.Y.Z` form. An identical corroborator
MIDI file establishes only that one intermediate result. Compare the final
expanded chart events separately.

## Legacy CRNN Contract (`src/models/crnn_contract.py`)

The standalone batch orchestrator (`src/main.py`) supports `GuitarTabCRNN` (`src/ml/crnn_transcriber.py`):
- 5-layer TabCNN encoder (`32 → 64 → 128 → 128 → 128`) + 4-layer TransformerEncoder (`d_model=768`, 8 heads, `ff=3072`)
- CQT input: 168 bins (`24 bins/octave`, `fmin=E2`, `22050 Hz`, `hop_length=512`)
- Independent sigmoid outputs across 6 strings (physical model frets `0–19`, chart storage `0–24`)
- Production admission requires a SHA-256-verified artifact contract (`CRNN_MODEL_CONTRACT`).

## Optional Multimodal QA & Evidence Boundaries

On single-GPU hosts (such as an RTX 5090), PyTorch VRAM must be released (`gc.collect(); torch.cuda.empty_cache()`) before launching local LLM/VLM servers:

- **Phase B (`Gemma 4 12B` via `llama-server`)**: Advisory A/B fretboard voicing (Task B) and false-technique pruning (Task C) using GBNF-constrained JSON (`enable_task_a=False`) and mathematically verified pitch/playability checks (`verify_and_apply_vlm_edits()`).
- **Phase C (`Qwen 27B` Vision Jury)**: Tie-breaker on 2–1 split votes (`src/ml/vlm_jury_adjudicator.py`).
- **Deterministic & Human Review Safeguards**: Local VLM `keep` verdicts are advisory and never substitute for deterministic geometry checks (`scripts/review_feedpak_grips.py`), acoustic vocal-octave screens, or blind human listening packets (`keyboard_listening.zip`, rhythm transient packets, vocal octave downloads).
