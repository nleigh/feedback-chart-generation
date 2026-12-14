# Track 04 — Post-TART (2025–Late 2026) Guitar Charting Research Roadmap & Session Specs

**Goal:** Translate verified 2025–late 2026 guitar transcription, tablature disambiguation, expressive-technique, source-separation, and chart-evaluation breakthroughs into self-contained, test-verified upgrades for the standalone open-source V10 pipeline (`ROADMAP.md` milestones `P2.3b`, `P3.3`, and unseen-recording holdout promotion).

---

## 0. Already Implemented Baseline (Do Not Re-Implement)

Five enhancements from TART v1 (`arXiv:2510.02597`, Oct 2025) are already implemented in the repository (`tests/ml/test_tart_paper_enhancements.py`):

1. **26-D Pitch/Chroma/Interval Technique Features** (`src/ml/neural_guitar_heads.py`, `src/ml/technique_detector.py`, `src/training/trainers/technique.py`): 16-D acoustic + 10-D normalized MIDI pitch, adjacent pitch intervals, and 7-bin note-centered CQT chroma profile, with legacy 16-D JSON fallback.
2. **Onset-Anchored 3-Window Bend Archetype Segmentation** (`src/ml/technique_detector.py`): Early/mid/late contour segmentation distinguishing `bend`, `pre_bend_release`, `bend_and_release`, and `grace_slide`.
3. **Compound Open-String + Index-Anchor Biomechanical Penalty** (`src/ml/biomechanical_decoder.py`): `0.35 * max(0, fret - anchor)` extra Viterbi transition penalty when jumping to high frets while holding an open string alongside a low-position anchor.
4. **Simultaneous Chord Fret-Span Outlier Suppression** (`src/ml/lead_tab_refiner.py`, `src/ml/chart_arrangement_enhancer.py`): Drops low-confidence stretch outliers exceeding `max_chord_fret_span = 5` among fretted (`fret > 0`) notes.
5. **Sub-30 ms Transient Filtering & Noisy-MIDI Conditioning Curriculum** (`src/training/trainers/stage1.py`, `src/training/trainers/audiofret.py`): Filters `< 30 ms` annotation glitches and injects controlled onset jitter / drops / octave flips during `AudioFret` training.
6. **Bidirectional Local Transient Onset Re-Snapping (`AG-PT-set`, Stefani et al. AM 2024)** (`src/ml/tab_note_acoustics.py` `snap_onset_to_local_transient()`): Re-snaps acoustic/technique onset indices bidirectionally within `[-30 ms, +25 ms]` (neighbor-midpoint clamped) to the sharpest non-overlapping RMS transient (`min_rise_db=3.0`, `min_improvement_db=1.5`) so late annotations/detections do not straddle pick transients in `pre_db`, while leaving flat sustains and legato attacks untouched. Reuse `snap_onset_to_local_transient()` when slicing `AudioFret` patches (`T-R26-2`) and `T-R26-3` temporal sequences.

---

## 1. Execution Order & Dependency Map

- **Code-Only Immediate Wins (Zero External Downloads Required):**
  - **`T-R26-1` (`P4`)**: `ChartGenEval` Multi-Grid Phase Estimator `S(δ)`, `p99`/`p95` Tail QA Gates & Separator `p-centre` Transient Audit (`arXiv:2607.12857`, `arXiv:2609.04224`).
  - **`T-R26-2` (`P3`)**: `Noise2Fret` Spectral Brightness + Flux `AudioFret` Conditioning, Differentiable Playability Losses & Explicit Note-Event Tokens (`arXiv:2608.30854`, `arXiv:2607.26440`).
- **Model Head & Foundation-Latent Upgrades (`ROADMAP P2.3b` & Stage-1/3):**
  - **`T-R26-3` (`P1`)**: TART v2 `160K` Temporal `Conv1D-BiGRU` Multi-Label Technique Head + Open Technique Dataset Adapters (`arXiv:2609.11904`, `EG-IPT`, `Guitar-TECHS`, `GOAT`).
  - **`T-R26-4` (`P2`)**: Frozen `MuScriptor` Layer-19 (`100 Hz`) Continuous Feature Tap for Technique & `AudioFret` Conditioning (`arXiv:2610.14955`, `arXiv:2607.08168`).
  - **`T-R26-5` (`P5`)**: Stage-1 `30 s` Two-Phase Rewind Curriculum, Sim2Real Frozen Velocity Submodule & Rhythm Strumming Direction Head (`arXiv:2609.11904`, `arXiv:2606.24912`, `arXiv:2508.07973`).
- **Targeted Separation, Corpus Scaling & High-Gain / Rare-Technique R&D (`ROADMAP P3.3`):**
  - **`T-R26-6` (`P6`)**: Note-Activity-Conditioned Centered Dual-Guitar Separation with PIT + Mixture Consistency (`arXiv:2507.01172`).
  - **`T-R26-7` (`P7`)**: SimCLR Amp-Tone Cross-Attention for `stage1_hft.py` & Controllable Flow-Matching Rare-Technique Synthesis (`arXiv:2504.07406`, `arXiv:2510.21872`, `arXiv:2610.36786`).
  - **`T-R26-8` (`P8`)**: `NoteEM` / Stage-1 Posterior Monotonic DTW Note Alignment to Rescue Drifting Corpora (`ICML 2022`, `arXiv:2402.15258`).

---

## 2. Detailed Self-Contained Task Specifications

### Task `T-R26-1` (`P4`): `ChartGenEval` Whole-Chart Multi-Grid Phase Estimator, Tail Glitch Gates & Separator Transient Audit

- **Primary Sources:**
  - Jhen-Ke Lin, *"ChartGenEval: Holistic Evaluation for Rhythm-Game Chart Generation"*, `arXiv:2607.12857` (Jul 2026; `https://github.com/JacobLinCool/ChartGenEval`).
  - Chuxin Ding, *"Beyond SDR: How Music Source Separation Reshapes Rhythm-Relevant Signal Properties"*, `arXiv:2609.04224` (Jul/Sep 2026).
- **Read First:**
  1. `src/audio/beat_meter_tracker.py` (beat, downbeat, and meter grid structures)
  2. `src/pipeline/stages/qa_policy.py` and `src/pipeline/stages/qa_review.py`
  3. `src/training/qa_quality.py`, `src/training/event_metrics.py`, and `src/training/checkpoint_evaluator.py`
  4. `scripts/check_holdout_promotion.py`
- **Problem Diagnosis:**
  1. Song-wide beat-grid vs. note-onset phase shifts of `15–65 ms` occur on real tracks without a reference chart to detect them.
  2. Mean F1 hides localized 1–2 bar glitch bursts (unplayable NPS spikes or timing-tail blowups), while naive LM perplexity and self-similarity *reward* boring repetitive loop collapse (`-37%` perplexity, `+62%` self-similarity in `2607.12857`).
  3. Mask-based stem separators (`BS-Roformer`, `Demucs`) alter attack slopes and shift perceptual attack centers (`p-centres`) even at high SDR (`2609.04224`), biasing fixed DSP thresholds (`attack_rise_db`, `flux_ratio`).
- **Implementation Spec:**
  1. Create `src/training/chart_eval_diagnostics.py` (stdlib + `numpy` only so core/QA paths stay lightweight):
     - **`estimate_multigrid_phase_offset_sec(note_onsets_sec, bar_times_sec, beat_times_sec, eighth_times_sec, search_range_sec=0.080, step_sec=0.001, tau_sec=0.012)`**:
       - Evaluates candidate global shift $\delta \in [-0.080, +0.080]$ s:
         $$S(\delta) = \frac{1}{N}\sum_{i=1}^{N} \sum_{g \in \{\text{bar},\text{beat},\text{8th}\}} w_g \exp\!\left(-\frac{d_g(t_i - \delta)^2}{2\tau^2}\right)$$
         with weights $(w_{\text{bar}}, w_{\text{beat}}, w_{\text{8th}}) = (0.2, 0.3, 0.5)$ and $\tau = 0.012$ s (`ChartGenEval` verified `< 3 ms` error on `169/170` charts).
       - Returns `PhaseAlignmentReport(best_offset_ms, peak_score, z_prominence, flagged)` where `flagged = abs(best_offset_ms) >= 15.0 and z_prominence >= 2.5` (requires `N >= 24` notes).
     - **Tail & Collapse Metrics (`compute_chart_tail_diagnostics`)**:
       - `local_nps_p95`: 95th percentile of 1.0 s sliding-window note density (`notes/sec`) and `max_nps_spike_ratio = local_nps_p95 / max(median_active_nps, 0.5)`.
       - `four_gram_repeat_ratio`: fraction of repeated `(delta_string, delta_fret, quantized_ioi_bin)` 4-grams flagged when outside a configurable `[p10, p90]` typicality band (`collapse_high` for loop collapse, `erratic_low` for random scatter). **Do not** use raw unbanded perplexity or self-similarity as higher-is-better scores.
       - Reference-paired tail metric `onset_timing_error_p99_ms` in `src/training/event_metrics.py` & `checkpoint_evaluator.py`: 99th percentile absolute onset error (`ms`) across matched events.
     - **Separator `p-centre` Transient Drift Audit (`measure_separator_transient_drift`)**:
       - Given paired clean/reference stem vs. separated stem (or mix onset band), computes energy-envelope perceptual attack center (`p-centre` via log-derivative peak between `10%` and `90%` attack rise) and reports `p_centre_shift_median_ms`, `p_centre_shift_p95_ms`, and `attack_rise_delta_db`.
  2. Wire `estimate_multigrid_phase_offset_sec` and `compute_chart_tail_diagnostics` into `chart_report.json` QA diagnostics (`src/pipeline/stages/qa_policy.py`) as non-destructive telemetry (`qa_diagnostics.phase_alignment`, `qa_diagnostics.tail_metrics`), and add optional `--max-p99-onset-ms` / `--max-nps-p95-regression` gates to `scripts/check_holdout_promotion.py` while keeping existing 4-metric receipts 100% backward-compatible.
- **Verification & Acceptance:**
  - Add `tests/training/test_chart_eval_diagnostics.py`:
    1. Synthesize 64-note beat-locked patterns with injected `+22 ms`, `-45 ms`, and `+58 ms` offsets; assert `abs(best_offset_ms - true_offset_ms) < 3.0`.
    2. Verify a 1-bar 28-NPS glitch burst leaves mean density modest but triggers `local_nps_p95`, and a 4-note repeating loop triggers `collapse_high`.
    3. Verify `measure_separator_transient_drift` accurately detects a smoothed attack ramp (`+14 ms` `p-centre` lag).
    4. Verify `scripts/check_holdout_promotion.py` still passes existing 4-metric receipts unchanged.

---

### Task `T-R26-2` (`P3`): `Noise2Fret` Spectral Brightness + Flux Conditioning, Differentiable Playability Losses & Explicit Note-Event Tokens

- **Primary Sources:**
  - Riccardo Simionato & Louis Bigo, *"Noise2Fret: Playability-Aware Audio-to-Tablature Guitar Transcription via Diffusion Models"*, `arXiv:2608.30854` (Aug 2026 / ISMIR 2026; `https://github.com/RiccardoVib/Noise2Fret`).
  - Jing-Tang Hsu et al., *"Explicit Note-Event Tokenization and Pitch-Validity Constrained Decoding for Symbolic Guitar Tablature Generation"*, `arXiv:2607.26440` (Jul 2026; `https://github.com/MusicGuitarTab/GuitarTab`).
- **Read First:**
  1. `src/ml/tart_audiofret.py` (`AudioFeatureConfig`, `AudioFeatureExtractor`, `V3ConstrainedProcessor`, checkpoint loader)
  2. `src/training/trainers/audiofret.py` and `scripts/finetune_tart_audiofret.py`
  3. `src/training/audiofret_decoder_context.py` and `src/ml/audiofret_vocabulary.py`
- **Problem Diagnosis:**
  1. `AudioFret`'s 200 ms note CNN (`AudioFeatureExtractor`) takes a 1-channel `64-mel` patch (`in_ch = 1`). `Noise2Fret` Table 3 proves that adding framewise **Spectral Brightness (`> 1,500 Hz` energy ratio)** (encoding wound-string higher-fret HF damping/stiffness) and **Spectral Flux** significantly boosts precision, recall, and Tab Disambiguation Rate (`0.993` on GOAT).
  2. Cross-entropy over discrete `TAB<s,f>` tokens treats a 1-fret miss identically to a 14-fret jump (`Noise2Fret` §3.4).
  3. Implicit decoder note lifespans (`TAB<s,f>` + `TIME_SHIFT` without explicit note-off markers) cause severe small-corpus fine-tuning overfitting (`0.49%` vs. `98.06%` on François Leduc in `2607.26440`).
- **Implementation Spec:**
  1. **3-Channel Spectral-Cue `AudioFeatureExtractor` (`src/ml/tart_audiofret.py`)**:
     - Add `use_spectral_cues: bool = False` and `brightness_cutoff_hz: float = 1500.0` to `AudioFeatureConfig`.
     - When `use_spectral_cues=False` (default), `in_ch = 1` so existing fine-tuned `AudioFret` weights load identically with zero changes.
     - When `use_spectral_cues=True`, `in_ch = 3`:
       - Channel 0: log-mel `(64, T_patch)`.
       - Channel 1: **Spectral Brightness** $B(t) = \frac{\sum_{f > 1500\text{ Hz}} |X(f, t)|^2}{\sum_{f} |X(f, t)|^2 + 10^{-8}}$, broadcast across the 64 frequency rows `(64, T_patch)`.
       - Channel 2: normalized positive **Spectral Flux** $SF(t) = \frac{1}{F}\sum_f \max(0, \log(1+|X(f,t)|) - \log(1+|X(f,t-1)|))$, broadcast `(64, T_patch)`.
     - Add `expand_pretrained_first_conv_to_spectral_cues(state_dict)` in `src/training/trainers/audiofret.py`: copies pretrained `(32, 1, 3, 3)` weights into slice `[:, 0:1, :, :]` and zero-initializes `[:, 1:3, :, :]` so warm-starting from 1-channel `AudioFret` checkpoints starts losslessly at step 0!
  2. **Differentiable Playability Auxiliary Loss (`src/training/playability_losses.py`)**:
     - Given decoder logits over the 150 `TAB<s,f>` vocabulary entries (`s ∈ 0..5`, `f ∈ 0..24`), compute temperature-scaled probabilities $p_{s,f}$ at each note step and evaluate:
       - **Expected Active Fret Error ($\mathcal{L}_{\text{pos}}$):** Huber/L1 distance between expected non-open fret $\hat{f} = \sum_{s, f>0} \tilde{p}_{s,f} \cdot f$ and ground-truth fret $f^* > 0$.
       - **Soft 6-String Activity Loss ($\mathcal{L}_{\text{str}}$):** $1 - \text{SoftJaccard}(\hat{a}, a^*)$ where $\hat{a}_s = \sum_f p_{s,f}$.
       - **Chord Span Hinge ($\mathcal{L}_{\text{span}}$):** across simultaneous chord clusters ($|\mathcal{C}| \ge 2$ fretted notes), $\max(0, (\max_{i \in \mathcal{C}} \hat{f}_i - \min_{i \in \mathcal{C}} \hat{f}_i - M_{\text{span}}) / M_{\text{span}})$ with $M_{\text{span}} = 5.0$ (or `6.0`).
       - **Explicit Exclusion:** Do **not** implement Circle-of-Fifths loss ($\mathcal{L}_{\text{CoF}}$); `Noise2Fret` Table 2 proved it degrades standalone Tab F1 (`0.740 → 0.722`).
     - Expose `playability_aux_weight: float = 0.15` in `src/training/presets/audiofret.yaml` and `trainers/audiofret.py` while keeping WiSE-FT `alpha=0.70` weight blending mandatory.
  3. **Optional Explicit `NOTE_ON_PITCH` / `NOTE_OFF_PITCH` Decoder Mode (`arXiv:2607.26440`)**:
     - Add opt-in `explicit_decoder_note_events: bool = False` in `audiofret_decoder_context.py` + `V3ConstrainedProcessor` state machine (`NOTE_ON_PITCH<p>` → constrained `TAB<s,f>` matching pitch `p` → `NOTE_OFF_PITCH<p>` at offset) for small-corpus real-guitar fine-tuning experiments without altering the default V10 tokenizer path.
  4. **Bidirectional Anchor-First Waypoint Pinning (`arXiv:2408.05024`) & Extended Tuning/Capo Conditioning (`arXiv:2506.14223`)**:
     - Inspired by Edwards et al.'s bidirectional MLM (`MIDI-to-Tab`), pass high-margin / single-valid-position `AudioFret` assignments (e.g., extreme low/high pitches or unique-span chord grips) as bidirectional anchor waypoints into `src/ml/biomechanical_decoder.py`'s forward–backward Viterbi smoother so upcoming grip bottlenecks pull preceding ambiguous notes into position ahead of time.
     - Expand `DEFAULT_CONDITIONING_TUNINGS` in `src/ml/tart_audiofret.py` beyond the 4 defaults (`Drop C`, `C# Standard`, `DADGAD`, `Open D/G`) alongside virtual capo/tuning transposition augmentation (`Fretting-Transformer`, `GuitarToday` / `DadaGP`).
- **Verification & Acceptance:**
  - Add `tests/ml/test_audiofret_spectral_and_playability.py`:
    1. Verify `use_spectral_cues=False` preserves exact bitwise output parity on existing 1-channel weights, and zero-initialized 3-channel warm-start produces identical initial logits (`atol=1e-6`) to 1-channel weights!
    2. Verify finite, non-zero gradients flow through `L_pos`, `L_str`, and `L_span` wrt decoder logits, and `L_span` is `0.0` for spans `<= M_span` and strictly positive for 9-fret stretches.
    3. Verify explicit note-event constrained processor masks invalid `(string, fret)` tokens and enforces `NOTE_ON → TAB → NOTE_OFF` ordering.

---

### Task `T-R26-3` (`P1` — `ROADMAP P2.3b`): Temporal `Conv1D-BiGRU` Multi-Label Technique Head & Technique Dataset Eligibility

- **Primary Sources:**
  - Akshaj Gupta et al., *"TART: A Modular Tool for Technique-Aware Audio-to-Tablature Guitar Transcription"*, `arXiv:2609.11904` (Sep 2026 / ISMIR 2026).
  - `EG-IPT` (`https://zenodo.org/records/15205644`, Apr 2025), `Guitar-TECHS` (`arXiv:2501.03720`, ICASSP 2025), `GOAT` (`arXiv:2509.22655`, ISMIR 2025).
- **Read First:**
  1. `src/ml/neural_guitar_heads.py` (`NeuralGuitarTechniqueHead`, `TECHNIQUE_CLASSES`)
  2. `src/ml/technique_detector.py` and `src/ml/tab_note_acoustics.py`
  3. `src/training/trainers/technique.py`, `scripts/train_neural_guitar_heads.py`, and `src/training/open_corpus_builder.py`
- **Problem Diagnosis:**
  - Even with our 26-D static MLP upgrade, collapsing an entire note's time evolution (`attack → sustain bend/vibrato → release`) into summary scalars caps full-song Macro F1 (`0.5044` on `technique_head_v2_1200`). TART v2 (`2609.11904` §4 & Table 2) proves a **160K-parameter temporal `Conv1D-BiLSTM/BiGRU`** over `(128 × 92)` per-note frame sequences reaches **`95.9%` Macro F1** vs. `71.6%` for a 2.08M-param static MLP. However, TART v2 uses a **single-label softmax** (§8 limitation), which cannot represent simultaneous `bend + vibrato` or `palm_mute + hammer_on`.
- **Implementation Spec:**
  1. **Per-Note Sequence Extractor (`extract_note_temporal_sequence` in `src/ml/tab_note_acoustics.py` / `neural_guitar_heads.py`)**:
     - At `sr = 22050`, `hop_length = 512` (`~23.2 ms`), slice up to `T_max = 128` frames (`~2.97 s`, zero-padded with boolean mask for shorter notes) starting `-2` frames (`~46 ms` pre-attack) before note onset.
     - Extract `92` features per frame: `40 MFCC + 40 log-mel + 12 CQT chroma`, **z-normalized per feature across the active unpadded frames** of each note (plus static conditioning vector: normalized MIDI pitch, prev/next semitone interval, duration log-seconds).
  2. **Multi-Label `TemporalGuitarTechniqueHead` (`src/ml/neural_guitar_heads.py`)**:
     - Architecture (`~160K` parameters):
       `Conv1d(92, 64, kernel_size=3, padding=1) + BatchNorm1d + GELU` →
       `Conv1d(64, 128, kernel_size=3, padding=1) + BatchNorm1d + GELU` →
       packed/masked `GRU(128, 64, bidirectional=True, batch_first=True)` →
       masked attention pooling `(B, 128)` concatenated with static pitch/interval context →
       `Linear(..., 128) + GELU + Dropout(0.2) + Linear(128, len(TECHNIQUE_CLASSES))`.
     - **Multi-Label Sigmoid Output:** Train with class-balanced `BCEWithLogitsLoss` (`pos_weight` capped at `12.0` + per-class validation F1 threshold calibration stored in checkpoint metadata) so compound articulations (`bend + vibrato`, `palm_mute + hammer_on`) co-activate cleanly.
     - Maintain automatic dispatcher in `technique_detector.py`: loads `.safetensors`/`.pt` `TemporalGuitarTechniqueHead` when present, falls back seamlessly to JSON `NeuralGuitarTechniqueHead` (`26-D` or `16-D`) or `dsp_rules`.
  3. **Open Technique Dataset Adapters (`src/training/open_corpus_builder.py`)**:
     - Review adapters for `EG-IPT`, `GOAT`, `AG-PT-set` and `Magcil` alongside `GuitarTechs` in `src/training/guitar_techs_midi.py`. Apply [R-03](12-15-charting-research.md#r-03--p0--audit-source-eligibility-and-test-alignment-failures) before combining eligible data. Keep related performances and microphone captures in the same split. Mask missing technique labels.
     - Keep IDMT-SMT-Chords in synthetic chord evaluation only. Retain original annotations when applying `snap_onset_to_local_transient()` to derive training windows. Confirm download sizes and destinations before fetching any data.
- **Verification & Acceptance:**
  - Add `tests/ml/test_temporal_technique_head.py`:
    1. Verify parameter count is `< 250_000`, variable-length note masks prevent padding leakage, and simultaneous multi-label targets (`palm_mute + hammer_on`, `bend + vibrato`) converge cleanly on synthetic sequence fixtures.
    2. Verify `technique_detector.py` preserves backward compatibility with existing JSON `technique_head.json`.

---

### Task `T-R26-4` (`P2`): Frozen `MuScriptor` Layer-19 (`100 Hz`) Continuous Feature Tap

- **Primary Sources:**
  - Sojeong An, Nathan Pruyne, Chris Donahue, & Dasaem Jeong, *"Transfer Learning for Rhythm Game Chart Generation from Music Transcription and Across Games"*, `arXiv:2610.14955` (Oct 2026).
  - Simon Rouard et al., *"MuScriptor: An Open Model for Multi-Instrument Music Transcription"*, `arXiv:2607.08168` (Jul 2026 / ISMIR 2026).
- **Read First:**
  1. `src/ml/muscriptor_transcriber.py` and `src/training/muscriptor_lora.py`
  2. `src/ml/neural_guitar_heads.py` and `src/ml/tart_audiofret.py`
- **Problem Diagnosis:**
  - Currently `MuScriptor-Large` is only used to emit discrete MIDI notes (`corroboration_midi`), incurring TART's documented `17.75 pp` discrete-MIDI bottleneck. An & Donahue (`2610.14955`) prove that probing **frozen `MuScriptor` encoder Layer 19 of 24** (`501 frames × 1024-D` per `5.0 s` window = `100 Hz`) with a lightweight cross-attention head beats discrete cascades, `YourMT3+` PerceiverTF latents, `MERT`, and full encoder fine-tuning.
- **Implementation Spec:**
  1. Add an opt-in hidden-state tap `extract_muscriptor_layer19_features(audio_path, layer_index=18, cache_path=...)` in `src/ml/muscriptor_transcriber.py`:
     - Registers a PyTorch `register_forward_hook` on encoder block `18` (`0-indexed`, i.e., Layer 19 of 24) during existing Phase-A `MuScriptor` inference so **zero extra `MuScriptor` forward passes** are needed!
     - Stores stitched `100 Hz` float16 features `(T_100hz, 1024)` (or linear-projected `256-D` when caching to disk) keyed by SHA-256 of `(audio_sha256, model_sha256, layer_index)`.
  2. Expose optional `muscriptor_latent_proj: nn.Linear(1024, 256)` fusion hooks in:
     - `TemporalGuitarTechniqueHead` (`T-R26-3`): mean+attention-pools `100 Hz` Layer-19 frames over `[onset - 0.05s, offset + 0.05s]`.
     - `AudioFret` note token conditioning (`tart_audiofret.py`): adds projected note-onset Layer-19 context `[onset - 0.04s, onset + 0.16s]` to the 200 ms note embedding when `--use-muscriptor-latents` is enabled.
  3. **Guardrail (`2610.14955` negative transfer finding):** Train downstream heads strictly on isolated/guitar-specific annotations—never co-train on full-mix multi-instrument rhythm-game charts (`osu! mania`).
- **Verification & Acceptance:**
  - Add `tests/ml/test_muscriptor_layer19_tap.py` with a mock 24-layer encoder verifying hook capture on block `18`, stitching overlap alignment at `100 Hz`, SHA-256 cache invalidation, and clean hook removal (`handle.remove()`) in `finally` blocks.

---

### Task `T-R26-5` (`P5`): Stage-1 `30 s` Two-Phase Rewind Curriculum, Sim2Real Frozen Velocity Submodule & Strumming Head

- **Primary Sources:**
  - TART v2 (`arXiv:2609.11904` §3.2, Sep 2026).
  - Jackson Loth, Xavier Riley, Simon Dixon, & Emmanouil Benetos, *"Velocity Prediction in Automatic Guitar Transcription"*, `arXiv:2606.24912` (Jun 2026).
  - Sebastian Murgul et al. (Klangio & KIT), *"Joint Transcription of Acoustic Guitar Strumming Directions and Chords"*, `arXiv:2508.07973` (Aug 2025 / ISMIR 2025).
- **Read First:**
  1. `src/ml/tart_stage1.py` (Kong CRNN onset/offset/frame/velocity submodules)
  2. `src/training/trainers/stage1.py`, `scripts/finetune_tart_stage1.py`, and `src/training/guitar_augmentations.py`
  3. `src/ml/chart_arrangement_enhancer.py`
- **Implementation Spec:**
  1. **`30 s` Window (`10 s` Hop) + Two-Phase Rewind Curriculum (`trainers/stage1.py`)**:
     - Support `window_sec: 30.0`, `hop_sec: 10.0` (maintaining Kong **FP32+TF32** precision rule and gradient accumulation for VRAM).
     - Implement `--curriculum two_phase_rewind`: Phase 1 trains clean while keeping a rolling ring buffer of step checkpoints; on clean val plateau, automatically rewinds `rewind_steps = 2000` prior to the best clean step (escaping sharp clean-only minima) and runs Phase 2 with stochastic noise + **`EchoThief`** real measured room IRs (`115` spaces, Warren 2015 — **explicitly disabling** heavy parametric EQ and long synthetic piano reverb per `2609.11904` §3.2).
  2. **Sim2Real Frozen Velocity Transfer (`--freeze-velocity-submodule`, `arXiv:2606.24912`)**:
     - Add `freeze_velocity_submodule(model)` for Kong Stage-1 (`velocity_model` parameters `requires_grad = False`, `eval()` mode on velocity BatchNorms) and omit `loss_velocity` (`L = L_onset + 0.1 * L_offset + L_frame`) whenever training on real guitar corpora whose reference MIDI velocities are constant/uncalibrated (`velocity == 100` in `GAPS`/`GOAT`/MusicXML tabs).
     - Wire predicted note velocities `[1..127]` into `chart_arrangement_enhancer.py` for accent (`velocity >= 108` & `+6 dB` local prominence) and ghost-note suppression (`velocity <= 28` uncorroborated).
  3. **Pre-Stage-3 Continuous-Contour Bend Staircase De-Fragmentation (`FretNet` `arXiv:2212.03023`, `Basic Pitch`)**:
     - Before feeding Stage-1 MIDI into `AudioFret`, coalesce spurious `p → p ± 1..3` semitone staircase phantom re-attacks in `src/ml/lead_tab_refiner.py` whenever continuous CQT / `Basic Pitch` 33-cent pitch contour glides monotonically without a broadband pick transient (`attack_rise_db < 1.2 dB`), preserving the full sustained base note for `bnv` bend extraction.
  4. **Optional Rhythm Strumming Direction Head (`arXiv:2508.07973`)**:
     - Add lightweight 2-channel (`down_strum`, `up_strum`) triangular-target (`J = 5` frames) regression head for Rhythm Guitar arrangements, trained by **jointly pooling** synthetic + real recordings with `±6` semitone pitch-shift augmentation (which `2508.07973` Table 4–5 proves outperforms sequential pretrain→finetune).
- **Verification & Acceptance:**
  - Add `tests/training/test_stage1_rewind_and_frozen_velocity.py` verifying: (a) velocity submodule weights remain bitwise unchanged across optimizer steps when `--freeze-velocity-submodule` is active while onset/frame weights update, and (b) checkpoint ring-buffer rewind selects `best_step - rewind_steps` accurately.

---

### Task `T-R26-6` (`P6` — `ROADMAP P3.3`): Note-Activity-Conditioned Dual-Guitar Separation with PIT + Mixture Consistency

- **Primary Sources:**
  - Nikolaos Glytsos et al., *"Joint Transcription and Source Separation of Guitar Duets"*, `arXiv:2507.01172` (Jul 2025; `GuitarDuets` Zenodo `12802440`).
  - `Beyond SDR` (`arXiv:2609.04224`, transient preservation audit from `T-R26-1`).
- **Read First:**
  1. `src/audio/lead_rhythm_separator.py`
  2. `src/ml/separator_backend.py` and `src/pipeline/stages/separation.py`
- **Problem Diagnosis:**
  - When Lead and Rhythm guitars are both panned near center, azimuth separation falls back to shared/ambiguous stems, and unconditional 2-guitar neural splitters suffer "Guitar-2 collapse" (`4.95 dB` vs `1.01 dB` SDR in `2507.01172`) or pure pitch-register splitting (`listra92`).
- **Implementation Spec:**
  1. Prototype `ScoreConditionedDualGuitarSeparator` (`src/audio/dual_guitar_pit_separator.py`) registered behind the modular separator plugin registry:
     - Takes centered/ambiguous guitar stem `x_guitar` plus 2-stream coarse note-activity priors `(P_lead, P_rhythm)` (`(2, 88, T)` from `MuScriptor` Programs `29`/`26` or dual-pass contour tracker).
     - Injects projected activity conditioning into spectral + temporal encoder bottleneck (`Hybrid Demucs` / `Mel-Band RoFormer` adapter).
     - Trains on `GuitarDuets` + synthetic dual-stem mixes using **Permutation-Invariant Training (PIT) + L1 mixture consistency**:
       $$\mathcal{L} = 0.8\,\min_{\pi \in S_2}\sum_{k=1}^{2}\|\hat{g}_{\pi(k)} - g_k\|_1 + 0.2\,\|(\hat{g}_1 + \hat{g}_2) - x_{\text{guitar}}\|_1$$
  2. Gate candidate promotion on **all three** criteria on centered dual-guitar benchmarks: (a) SIR/SDR gain without Guitar-2 collapse, (b) zero register-cutoff artifacts on high-fret rhythm chords / low-string lead riffs, and (c) `T-R26-1` `p-centre` onset shift `< 5 ms`.
- **Verification & Acceptance:**
  - Unit tests verifying PIT permutation invariance, exact mixture-consistency residual projection option, and fallback preservation of caller-supplied fused stems per `AGENTS.md`.

---

### Task `T-R26-7` (`P7` — Optional High-Gain `hFT` & Rare-Technique Flywheel): `TIT` SimCLR Amp Conditioning & Flow-Matching Synthesis

- **Primary Sources:**
  - Yu-Hua Chen et al., *"Towards Robust Automatic Guitar Transcription with Tone and Content Variations"* (`TIT` & `EGDB-PG`), `arXiv:2504.07406` (Apr 2025).
  - Jackson Loth et al., *"GuitarFlow"*, `arXiv:2510.21872` (Oct 2025); Hsueh-Wei Fu, Yen-Tung Yeh, & Yi-Hsuan Yang, *"Expressive Guitar Synthesis via Controllable Latent Flow Matching"*, `arXiv:2610.36786` (Oct 2026).
- **Read First:**
  1. `src/ml/stage1_hft.py` and `src/training/presets/stage1_hft.yaml`
- **Implementation Spec:**
  1. If advancing `stage1_hft.py` as an alternative to Kong on high-gain rock/metal:
     - Normalize input segments to **`-12 dBFS`** (`2504.07406` §III).
     - Add a lightweight `ToneConditionEncoder` (`3–5 s` audio crop → `128-D` SimCLR embedding trained so same-amp passages attract across different riffs across `>= 64` diverse amp rigs—never `<= 4` presets, which overfits worse than clean DI!).
     - Inject tone embeddings via cross-attention **strictly into `stage1_hft.py`'s Stage-1 frequency/pitch-axis Transformer blocks**, leaving Stage-2 temporal Transformer blocks unmodified (`2504.07406` Table III: lifts high-gain Onset F1 from `50.1%` to `79.0%` and eliminates two-hand piano comping hallucinations).
  2. For rare articulations with `< 200` clean real examples (`pinch_harmonic`, `pre_bend_release`, `tap`): use offline controllable Tab→Audio synthesis (`GuitarFlow` / latent flow matching) from verified `.gp5`/MusicXML passages strictly as minority-class training augmentation, never as validation/holdout ground truth.

---

### Task `T-R26-8` (`P8` — Corpus Scaling & Sub-Frame Alignment): `NoteEM` / Stage-1 Posterior Monotonic DTW Note Alignment

- **Primary Sources:**
  - Ben Maman & Amit H. Bermano, *"Unaligned Supervision for Automatic Music Transcription in the Wild"* (`NoteEM`), ICML 2022 (`arXiv:2204.04515`).
  - Xavier Riley, Drew Edwards, & Simon Dixon, *"High Resolution Guitar Transcription via Domain Adaptation"*, ICASSP 2024 (`arXiv:2402.15258`).
- **Read First:**
  1. `src/training/open_corpus_builder.py`
  2. `src/ml/tart_stage1.py` (Kong onset posterior roll extraction)
- **Problem Diagnosis:**
  - `open_corpus_builder.py` currently relies on a single global CQT lag (`|lag| <= 35 ms`, `z >= 2.2`) and rejects entire songs whenever human rubato, live tempo drift, or bar-grid piecewise skew smears global correlation—discarding otherwise high-value tabs while leaving admitted notes with up to `±35 ms` local jitter.
- **Implementation Spec:**
  1. Add `src/training/posterior_note_aligner.py` implementing opt-in monotonic piecewise / constrained DTW alignment (`--align-mode posterior_dtw`) that aligns tab note onsets directly against frozen Kong Stage-1 pitch-specific onset posteriors within a bounded local slack (`±150 ms`), emitting per-phrase alignment confidence masks (`mask_roll = 0` on locally unaligned bars instead of dropping the whole track).
  2. Wire `--align-mode global_cqt|posterior_dtw` into `open_corpus_builder.py`, recording per-song median/p95 warp shift and aligned-note coverage in `corpus_manifest.json` while keeping artist-disjoint holdout isolation untouched.
- **Verification & Acceptance:**
  - Add `tests/training/test_posterior_note_aligner.py` applying a smooth `0 → +120 ms` linear tempo drift to synthetic note-onset posteriors and verifying `< 8 ms` post-alignment MAE, strict monotonicity, and masking of uncorroborated dropout bars.

---

## 3. External Datasets & IRs Reference (Confirm Size & Storage Before Downloading)

Per workspace rules, **do not auto-download** any dataset below without first reporting exact archive size, extracted footprint, SHA-256/revision, and target `MODELS_DIR` / corpus-drive free space to the user:

| Dataset / Asset | Citation / URL | Content | Primary Target Tasks |
|---|---|---|---|
| **`EG-IPT`** | [Zenodo 15205644](https://zenodo.org/records/15205644) | Isolated single notes from one guitarist with multiple microphone captures | T-R26-3 · Technique classification with grouped takes |
| **`AG-PT-set`** | [Zenodo 10159492](https://zenodo.org/records/10159492) | Monophonic acoustic material with millisecond onset labels for techniques 1–8 of 12 | T-R26-3 · Mask unsupported classes |
| **`Magcil`** | Mitsou et al., *Data in Brief* 52 (2024) | Multimodal electric guitar playing techniques | `T-R26-3` (`P2.3b` Technique Head) |
| **`IDMT-SMT-Chords`** | [Fraunhofer IDMT](https://www.idmt.fraunhofer.de/en/publications/datasets/chords.html) | 16 MIDI-generated audio files | R-03 · Synthetic chord evaluation only |
| **`Guitar-TECHS`** | `arXiv:2501.03720` (ICASSP 2025) | `5+ h` DI + amp + mic + hexaphonic MIDI techniques/excerpts | `T-R26-3`, `T-R26-2` |
| **`GOAT`** | `arXiv:2509.22655` (ISMIR 2025) | `5.9 h` real DI electric guitar + aligned `.gp` tabs & amps (note: down-weight unannotated *Let Ring* sustain offsets) | `T-R26-2`, `T-R26-3`, `T-R26-5` |
| **`EGDB` / `EGDB-PG`** | Chen et al., ICASSP 2022 / `arXiv:2504.07406` (Apr 2025) | `240` hexaphonic tabs (`EGDB`) / `514 h` across `256` amp×cab rigs (`EGDB-PG`) | `T-R26-7` (`stage1_hft` tone encoder) |
| **`GuitarDuets`** | `arXiv:2507.01172`, Zenodo `12802440` | Aligned 2-guitar duet stems + per-stream scores | `T-R26-6` (`P3.3` Dual-Guitar Split) |
| **`EchoThief` IRs** | Warren (2015, `echothief.com`) | `115` real-world room impulse responses (transient-preserving convolution) | `T-R26-5` (Stage-1 Phase-2 aug) |

---

## 4. Copy-Paste New-Session Prompts

### Session A — Code-Only QA & `AudioFret` Playability Upgrades (`T-R26-1` + `T-R26-2`)
```text
Read AGENTS.md, docs/tasks/README.md, and docs/tasks/04-post-tart-2025-2026-research-roadmap.md.
Execute T-R26-1 (ChartGenEval multi-grid phase estimator S(delta), tail/collapse QA diagnostics, and separator p-centre transient audit) and T-R26-2 (3-channel Spectral Brightness + Flux AudioFret conditioning with zero-init 1->3 channel warm-start and differentiable L_pos + L_str + L_span playability losses), preserving 100% backward compatibility with existing checkpoints and holdout receipts. Run ruff, mypy src, pytest, and python scripts/check_public_scope.py to 100% green.
```

### Session B — Temporal Technique Head v2 & `MuScriptor` Layer-19 Tap (`T-R26-3` + `T-R26-4` for `P2.3b`)
```text
Read AGENTS.md, docs/tasks/README.md, and docs/tasks/04-post-tart-2025-2026-research-roadmap.md.
Execute T-R26-3 (160K-param multi-label TemporalGuitarTechniqueHead over 128x92 per-note z-normalized frame sequences + EG-IPT/GOAT open_corpus_builder adapters, without downloading external archives until sizes/paths are confirmed) and T-R26-4 (frozen MuScriptor encoder Layer-19 100 Hz feature tap with SHA-256 caching and optional fusion into the technique head and AudioFret). Run ruff, mypy src, pytest, and python scripts/check_public_scope.py to 100% green.
```

### Session C — Stage-1 Rewind Curriculum & Frozen Sim2Real Velocity (`T-R26-5`)
```text
Read AGENTS.md, docs/tasks/README.md, and docs/tasks/04-post-tart-2025-2026-research-roadmap.md.
Execute T-R26-5 (30s/10s-hop Stage-1 windowing, two-phase 2000-step clean rewind curriculum without transient-smearing reverb/EQ, and --freeze-velocity-submodule Sim2Real velocity preservation wired into accent/ghost-note arrangement rules). Enforce Kong FP32+TF32 precision rules and verify ruff, mypy src, pytest, and python scripts/check_public_scope.py to 100% green.
```

### Session D — Centered Dual-Guitar PIT Separation (`T-R26-6` for `P3.3`)
```text
Read AGENTS.md, docs/tasks/README.md, and docs/tasks/04-post-tart-2025-2026-research-roadmap.md.
Execute T-R26-6 (prototype note-activity-conditioned 2-guitar separation with Permutation-Invariant Training + L1 mixture consistency behind the separator registry, gated on SIR/SDR, register-split checks, and T-R26-1 p-centre transient drift < 5 ms). Run ruff, mypy src, pytest, and python scripts/check_public_scope.py to 100% green.
```

### Session E — `NoteEM` Posterior Monotonic Note Alignment (`T-R26-8`)
```text
Read AGENTS.md, docs/tasks/README.md, and Task T-R26-8 in docs/tasks/04-post-tart-2025-2026-research-roadmap.md.
Execute T-R26-8 (create src/training/posterior_note_aligner.py for monotonic constrained DTW alignment of tab onsets against frozen Kong Stage-1 onset posteriors within +/-150 ms local slack, wire --align-mode global_cqt|posterior_dtw into open_corpus_builder.py with per-phrase confidence masking, and add tests/training/test_posterior_note_aligner.py verifying <8 ms MAE under 0->120 ms tempo drift). Run ruff, mypy src, pytest, and python scripts/check_public_scope.py to 100% green.
```
