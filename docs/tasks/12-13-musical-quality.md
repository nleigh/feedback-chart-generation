# Phases 12 and 13 · Musical accuracy and model qualification

[Task index](README.md) · [Stabilisation](11-stabilisation.md)

[R-01 to R-09 · Regression fixtures, data quality and model comparisons](12-15-charting-research.md#r-01--p0--prevent-false-and-missing-bass-attacks)

**Status** — Open. The V10 reference stays frozen. A completed experiment can reject a
candidate. Production adoption, checkpoint publication and a product release are separate decisions.

Start with MQ-01, MQ-02 and MQ-03 on development material. Run MQ-09 before admitting training
data. Keep the final cohort closed until MQ-09 passes and a single candidate is frozen.
Use [Track 04](04-post-tart-2025-2026-research-roadmap.md) for experiment designs.
Check the actual module, CLI wiring, tests and checkpoint in each checkout before scheduling a run.
Distinguish missing implementation, implemented prototype, trained candidate and qualified default.

## Phase 12 · Find and reduce audible errors

### MQ-01 · P0 · Freeze an independent regression suite

- Group recordings by artist and performance before splitting. Include isolated instruments and full
  studio and live mixes. Mark exposed, dense, quiet and late passages and preserve whole songs.
  Cover odd meter, capo, alternate tuning, silence, speech, room reflections and sustained chords.
- Record source and decoded audio digests, exact excerpts and time origins, reference revisions,
  instrument roles, annotation coverage and confidence. Have a second reviewer adjudicate disputed
  attacks, rests, pitches and note ends without seeing predictions. Treat missing labels as unknown.
- Capture the effective separator and role mode, Kong onset/frame 0.21/0.14 and zero onset shift,
  WiSE-FT AudioFret α=0.70, corroborator, refiner, technique head, export version and QA settings.
  Pin code, weights, seeds, dependencies and hardware. Label alternative stacks as separate baselines.
- **Acceptance** — Rerun the same baseline twice. Explain all changed output hashes and measure score
  variation, peak memory and seconds per audio minute. Save a versioned case manifest, scoring
  protocol and predeclared primary metric, improvement target and resource budget for each comparison.

### MQ-02 · P0 · Verify the evaluator and trace errors to their origin

Requires MQ-01. Carry stable event identifiers from detector output through role assignment,
refinement, arrangement and flattened exported notes. Record additions, removals, splits, merges
and shifted ends. Match each event at most once and count every unmatched attack in labelled regions.

- Cross-check onset, pitch and release matching with independent fixtures. Test a doubled unison,
  wrong string at the same pitch, truncated chord, extra attack in silence, delayed bend and empty part.
- For T-R26-1, replay known phase offsets, attack smoothing, dense spikes and repetitive loops.
  Report p99 timing error, p95 local notes per second and repetitive phrases alongside misses
  and false positives. Keep the diagnostics read-only until corroborated by human annotations.
- **Acceptance** — Hand-counted fixture totals agree at every stage. Produce per-song event tables,
  macro and pooled scores, paired uncertainty by artist and links to local audition clips. A deliberate
  genuine repeat survives unchanged. A silent output cannot score as a complete labelled performance.

### MQ-03 · P1 · Attacks, rests and sustain

Requires MQ-02. Reproduce the GuitarSet onset regression on the exact candidate and reference
revisions first. Trace unmatched attacks through export before another global threshold sweep.

- Label pick, continuation, mute, bleed and ambiguous events. Measure attack rise, spectral flux,
  upper-band decay, harmonic persistence, neighbouring-stem energy and inter-onset spacing on
  synthetic fixtures before tuning. Compare current DSP with logistic regression and a shallow tree.
- **Acceptance** — Report split and merged notes, missed fast picks, extra events per minute of
  rest, duration bias and release timing tails by role and density. Require fewer target errors
  without losing genuine repeated attacks or shortening independently verified held notes.

### MQ-04 · P1 · Bass-specific refinement

Use MQ-03 labels to examine the bass transcriber separately. Audit short adjacent intervals,
including pairs under 80 ms, against the isolated stem and full mix. Include muted attacks,
slides, octave harmonics, low tunings, kick bleed, fingerstyle and rapid repeated picking.

- Compare the existing splitter, splitter disabled and a calibrated bass-specific candidate on
  identical inputs. Inspect affected phrases near the beginning, middle and end by ear.
- **Acceptance** — Reduce duplicate detections with no drop in annotated re-attack recall.
  Report false splits per minute, octave errors, sustain F1 and a blind listening verdict.
  Keep isolated song corrections local and preserve intentional repeats.

### MQ-05 · P1 · Instrument attribution and centred guitars

Requires MQ-02. Start with mixture, BS-Roformer-SW and HTDemucs six-stem output. Compare fused
and role-separated paths on matching time grids. Label stereo, centred, unison, doubled and looped
guitars, plus keyboard, vocal and percussion interference. Test low Lead against high Rhythm.

- For P3.3 / T-R26-6, qualify the conditioned two-guitar PIT prototype on permitted duet material
  and independent electric mixes after MQ-09. Test swapped labels, wrong activity priors, silence
  and ambiguous passages. Preserve supplied fused stems and expose an explicit uncertain outcome.
- **Acceptance** — Record role confusion, lost attacks, leakage, p-centre shifts, mixture residual,
  exact fingering and runtime. Require improved SIR/SDR on paired stems, neither guitar collapsing,
  zero register-cutoff artifacts and the Track 04 attack-centre shift below 5 ms. Check downstream
  effects in full mixes. Reject improvements confined to isolated benchmark stems.

### MQ-06 · P1 · Phrase-aware fingering

Freeze MQ-02 MIDI, tuning, capo, pitches and expression. Compare pitch-valid Viterbi alone,
AudioFret plus Viterbi and a constrained search retaining alternative hand positions across phrases.
Check held strings, simultaneous occupancy, stretch, movement, open strings and chord transitions.

- Evaluate T-R26-2 brightness and flux inputs, playability losses and explicit note-event decoding
  separately. Check one-channel warm-start parity before training. Keep alternative inversions in
  adaptation experiments and score authentic positions separately.
- **Acceptance** — Preserve every sounding pitch and attack in the fixed-input test, produce no
  impossible simultaneous string assignments, and report reference F1, position changes, feasible
  grips and blind player preference across slow and fast material. Review the worst transitions.

### MQ-07 · P1 · Singing and playable melody

Requires MQ-01. Compare pYIN and verified SwiftF0 on independent pitch contours. Include RMVPE
only after an adapter produces reproducible output. Record the actual backend and every fallback.
Use both mix and isolated vocals with speech, harmony, repeated vowels, breath gaps and slides.

- **Acceptance** — Report voiced precision and recall, pitch and octave errors, false speech
  duration, lyric-boundary drift and missing rests. Repeat the playability trial on one fixed
  melody. Retain original pitches, identify every register shift and check real fret limits.
  Evaluate timing and string transitions with players independently of recognition scores.

### MQ-08 · P1 · Reviewer value and confidence

Use identical MQ-02 drafts for no review, deterministic checks, local Phase B and Phase B plus
a distinct Phase C. Serialize GPU use. Compare any external reviewer separately with explicit
permission for the selected material. Include verified defects and random clean controls.

- Calibrate confidence by error type on development data. Freeze thresholds and stratify by
  role, density and recording type. Measure reliability by probability band, calibration error,
  verified defects found per minute and missed defects in randomly sampled unflagged phrases.
- **Acceptance** — Account for every eligible item as reviewed, abstained, failed or skipped.
  Report defect precision and recall, corrections, harmful edits, blind preference and GPU minutes
  per verified improvement. Keep low-evidence changes advisory. A valid response alone earns no
  defect-detection credit.

## Phase 13 · Qualify data, train candidates and decide promotion

### MQ-09 · P0 · Re-establish corpus independence

Verify admission, exposure, split integrity and note lineage. Rebuild a ledger across manifests covering
originals, excerpts, re-encodes, paired channels, artist aliases, augmentations and inherited weights.
Trace exposure through training, calibration, model selection, examples and prior listening trials.

- Reconcile admission with actual loader iteration. Verify non-empty disjoint splits, reserved
  exclusions, 2D CQT absolute lag ≤35 ms and z ≥2.2, correct Rhythm-only masking, consistent
  channels, seam coverage and bounded memory. Quarantine uncertain lineage and exposed families.
- For T-R26-8 compare global alignment with posterior DTW on hand-timed rubato examples.
  Measure alignment error, order preservation and rejected spans. Keep the ±150 ms local limit
  and <8 ms mean absolute error target. Mask uncertain phrases and repeat admission checks.
- **Acceptance** — An independent reviewer can reconstruct all family assignments, exclusions
  and loader counts. Injected duplication, drift and split leakage fail. Freeze a fresh cohort if
  exposure invalidates independence. Keep recording identities, media and labels local.

### MQ-10 · P1 · Technique detection at full scale

Requires MQ-09 and fixed MQ-02 notes. For P2.3b and T-R26-3/4 compare DSP, the current head,
the 26-feature v2 MLP, temporal Conv1D-BiGRU and the incremental benefit of frozen MuScriptor
layer 19. Verify feature clock alignment and compound labels. Mask unsupported annotations.
Calibrate thresholds by class on validation only and verify checkpoint reload parity.

- **Acceptance** — Report precision, recall, F1, support and calibration per technique and tone.
  Check palm mutes, simultaneous bend and vibrato, slide destinations and bend curves at shared
  absolute times. Separate direct guitar and full mixes. Require the declared gain beyond repeat
  variation and retain a breakdown of regressions on rare classes before considering MQ-13.

### MQ-11 · P1 · Primary detector, dynamics and high-gain experiments

Requires MQ-05 and MQ-09. Compare native Kong and hFT with identical downstream processing.
Keep Kong in FP32+TF32 and hFT in BF16 with gradient checkpointing, chunk microbatch 4 and
learning rate ≤2.5e-5. Record model, optimizer, schedule and effective batch on resume.

- For T-R26-5 isolate 30-second windows, the 2,000-step clean rewind, frozen velocity prediction,
  strum direction and bend de-fragmentation. Compare corroboration disabled, MuScriptor and
  YourMT3+ separately. Check chunk seams, accent ranking, ghost notes and strum-direction accuracy.
- For optional T-R26-7 isolate high-gain tone conditioning. Pilot controllable tab-to-audio
  synthesis only with cleared training material and verified labels. Track synthetic provenance,
  keep generated variants in training and compare with equal-size real-only and resampled controls.
- **Acceptance** — Report complete-song matched and unmatched counts, final tab scores, memory
  and runtime. Stop if gains disappear in unseen real mixes or fall inside repeat variation.

### MQ-12 · P1 · Model registry and distribution

Start inventory immediately. Require MQ-09 lineage for trained models and MQ-13 approval for
a new default. Record source, immutable revision, SHA-256, format, compatible runtime, tokenizer,
base and adapter pairing, training recipe, data permissions, evaluation status and rollback revision.

- For P1.2b review every specialist artifact before versioned hosting. Distribute only approved
  files. Keep MuScriptor releases adapter-only with matching upstream and corpus terms. Keep
  unapproved artifacts outside the distribution manifest. Separate local availability from approval.
- **Acceptance** — On a clean installation fetch an approved immutable revision, verify against
  a trusted lock, run a known fixture offline and restore the previous revision. Corrupt, missing,
  mismatched and substituted files must fail clearly. Keep checkpoint binaries out of Git.

### MQ-13 · P0 · Blind promotion and rollback decision

Requires MQ-09, a frozen MQ-12 candidate and the applicable development results. Run one paired
comparison on identical inputs, arrangement roles, QA and rendering settings. Randomize A/B labels,
match loudness and collect independent hands-on votes before revealing identities. Preserve the
mapping, ties, uncertain observations and per-case evidence. Resolve incomplete votes before scoring.

- Run `python scripts/check_holdout_promotion.py paired.json` with the frozen identities. On builds
  that expose `--reserved-identities`, pass the local cohort file with that flag. Otherwise verify the
  configured cohort before running. Bind both run IDs to the independence and blind
  listening files and their SHA-256 digests. Test that missing cases and changed evidence fail.
- **Acceptance** — No mean regression in onset, pitch or exact string/fret F1 at 50 ms, sustain F1
  or bend F1. Candidate playability wins must equal or exceed baseline wins. Also require the
  declared improvement, resource budget and applicable experiment gates. Record approval, rejection
  or insufficient evidence with reasons, reviewer and rollback rehearsal. Keep defaults unchanged
  on failure or uncertainty and never tune against the reserved results.
