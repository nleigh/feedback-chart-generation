# Charting research tasks for phases 12–15

[Task register](README.md) · [Musical qualification](12-13-musical-quality.md) · [Editing and arrangements](14-15-editing-and-arrangements.md) · [Track 04](04-post-tart-2025-2026-research-roadmap.md)

**14 December 2026 · 14 open tasks.** Start R-01 and R-02 with generated fixtures.
Start R-03 before expanding the training pool. These priorities apply to chart
quality decisions. The original audit counts and release holds are unchanged.

See [development results and reproduction](#development-results-and-reproduction) for the current measurements.

## Work queue

- [ ] [R-01 · Prevent false and missing Bass attacks](#r-01--p0--prevent-false-and-missing-bass-attacks) · P0
- [ ] [R-02 · Preserve the intended pulse and bar positions](#r-02--p0--preserve-the-intended-pulse-and-bar-positions) · P0
- [ ] [R-03 · Audit source eligibility and test alignment failures](#r-03--p0--audit-source-eligibility-and-test-alignment-failures) · P0
- [ ] [R-04 · Compare beat decoders on identical activations](#r-04--p1--compare-beat-decoders-on-identical-activations) · P1
- [ ] [R-05 · Check disputed attacks against competing instruments](#r-05--p1--check-disputed-attacks-against-competing-instruments) · P1
- [ ] [R-06 · Track each guitarist through changes of musical role](#r-06--p1--track-each-guitarist-through-changes-of-musical-role) · P1
- [ ] [R-07 · Check local chart decisions against whole-song context](#r-07--p1--check-local-chart-decisions-against-whole-song-context) · P1
- [ ] [R-08 · Preserve per-string bends, releases and vibrato](#r-08--p1--preserve-per-string-bends-releases-and-vibrato) · P1
- [ ] [R-09 · Calibrate string evidence and abstain on weak partials](#r-09--p1--calibrate-string-evidence-and-abstain-on-weak-partials) · P1
- [ ] [R-10 · Rank chord sequences using expert playing examples](#r-10--p1--rank-chord-sequences-using-expert-playing-examples) · P1
- [ ] [R-11 · Check lyric timing against multiple vocal sources](#r-11--p1--check-lyric-timing-against-multiple-vocal-sources) · P1
- [ ] [R-12 · Audition an estimated individual note](#r-12--p2--audition-an-estimated-individual-note) · P2
- [ ] [R-13 · Follow a selected musician in performance video](#r-13--p2--follow-a-selected-musician-in-performance-video) · P2
- [ ] [R-14 · Predict practice difficulty from verified attempts](#r-14--p2--predict-practice-difficulty-from-verified-attempts) · P2

## Evidence required for every task

- Select the release profile, owner and reviewer. Save the original input and
  baseline revision, code and weight hashes, actual model settings, sample clock,
  seed, machine, peak memory and elapsed time. Give matched runs the same inputs.
- For experiments, predeclare a primary metric, smallest useful improvement,
  allowed regressions and compute budget before listening to candidate output.
  Compare per recording and artist, including worst cases, ties and abstentions.
  Separate authentic transcription, adaptation and personal preference scores.
- Keep generated controls, independently annotated development recordings and the
  sealed evaluation cohort separate. Never tune on the latter. Check exposed,
  dense and late passages on the exact performance with isolated parts and mix.
  Keep notation accuracy, blind guide listening and hands-on playability separate.
  [Piano research](https://arxiv.org/abs/2608.04511) motivates the distinction.
  Guitar-specific results must come from the guitar trials.
- Before fetching data or weights, check the publisher's terms, availability,
  revision, digest, archive and extracted sizes and free space. Follow the
  [dataset procedure](04-post-tart-2025-2026-research-roadmap.md). Keep source
  media, training data, private labels, model files and player histories local.
  Run optional models serially under the GPU lease. Provide a working off switch.
- For each checkbox in the queue, link a dated result with commands, fixture IDs,
  measured differences, skipped cases, regressions and rollback instructions.
  A reproducible negative experiment can close with a rejection decision.
  A defect stays open until the fix meets its acceptance checks. Leave the
  current V10 defaults in place unless the separate MQ-13 promotion gate passes.

## Regressions and corpus admission

### R-01 · P0 · Prevent false and missing Bass attacks

**Scope.** MQ-02 to MQ-04 and IN-02. Work in `src/ml/bass_transcriber.py`,
`src/pipeline/stages/companions.py` and `tests/ml/test_bass_transcriber.py`.
The current sustained-note test sets a lower bound on recovered attacks.
It can pass with additional attacks inside the phrase.

**Reproduce before changing detection.** In the public baseline `d3ace10`, the
following eight-note fixture emitted 15 events at 22,050 Hz, 68 at 44,100 Hz
and 69 at 48,000 Hz. At 48,000 Hz the last event was at 3.8413 s, although
the last pick was at 1.95 s. All eight target attacks had matches. The same
48 kHz case in monophonic mode still emitted 32 events. These measurements
cover the synthetic stem through JSON note serialisation only.

1. Use the existing `_synth_bass_note` helper on 4.6 s of mono float32 silence.
   Add eight A1 notes (MIDI 33, amplitude 0.50, brightness 0.35) starting at
   0.20 s, 250 ms apart. Leave a 10 ms gap before each new attack and let
   the last note ring for 2.1 s. Use 120 BPM and an identical mix copy.
2. Cross three sample rates with 250, 150, 125, 100 and 75 ms spacing and
   10 and 35 ms gaps. Run the resulting 30 cases in each monophonic setting.
   Record the per-case PCM digest. Separately give the splitter one merged
   A1 note from 0.20 s lasting 3.9 s. Check both entry points.
3. Trace energy candidates, spectral flux peaks, backtracked times, split and
   suppressed events, string assignment, interval repair and final wire events.
   Finalise once, serialise, reopen and call `flatten_chord_notes()`. Match
   each reference and prediction at most once within 25 ms, then report a
   second score at 50 ms. Charge unmatched predictions and missed references.
4. Compare disabled splitting, a time-based smoothed low-frequency power
   envelope, single ownership of each attack up to the following onset,
   and energy candidates combined with flux. Change one factor at a time
   before combining them. Check whether 256-sample windows follow waveform
   cycles at high rates. Measure true pick features before tuning any limits.
5. Probe either side of the 85 ms candidate and 120 ms split limits. Include
   sustained B0/E1/A1, polarity-inverted stereo, kick bleed, slides, tremolo,
   muted attacks, ringing overlaps and real quick repetitions. Use approved
   [annotated lines](https://www.idmt.fraunhofer.de/en/publications/datasets/bass_lines.html)
   and [isolated bass notes](https://www.idmt.fraunhofer.de/en/publications/datasets/bass.html)
   for evaluation within their terms.

**Accept when** the original example yields eight unique matches with zero
extras, including the ringing tail, at every rate in both modes. Compare
precision, recall, signed timing bias, p95 absolute error, pitch errors and
false attacks per minute of rest or sustain by spacing and rate. Require lower
false-split rates on independent material without losing genuine fast attacks.
Verify the reopened FeedPak against the approved event list. Reject simple
event deletion or a threshold change that hides an upstream timing problem.

### R-02 · P0 · Preserve the intended pulse and bar positions

**Scope.** MQ-02, E12 and ED-01. Start with `repair_beat_times()` and
`track_beats_and_meter()` in `src/audio/beat_meter_tracker.py`. Add tests to
`tests/audio/test_beat_meter_tracker.py`. Retain the existing dropout,
accelerando and odd-bar cases.

1. Supply 17 regular timestamps using `0.031 * phase + 60 * i / bpm` for
   phases 0–23 and indices 0–16. Exercise both 58 and 70 BPM floors with a
   maximum of 185. Test each boundary and ±0.01 BPM, plus 48, 55, 65, 80,
   120 and 200. Vary the input origin independently from the tempo.
2. The recorded 70 BPM input at the default floor produced 33 pulses in
   22 of 24 translations and 17 in the other two. At 65 BPM the default
   doubled the pulse while the 58 BPM setting preserved it. Both settings
   changed 48 to 96 and 200 to 100. This isolates repair from beat detection.
3. Stabilise equality comparisons. Preserve original timestamps and downbeat
   scores. Do not silently rescale a verified user grid. Evaluate original,
   half, double and compound interpretations using independent drum accents,
   harmony, phrase boundaries and downbeat support. Record why one was chosen.
   Mark filled gaps, extrapolated tails and fallback beats as inferred.
4. Offer two bar taps, an audible two-bar count-in, a pulse selector and a
   reversible lock. Preview the changed bar numbers and tempo map. Preserve
   performance seconds, note releases, bends, source offsets and locked bars.
   Check save, reopen, seek, loop, export and rollback.

**Accept when** translating a regular grid preserves pulse count, spacing
within output rounding and bar phase after subtracting the translation.
An explicitly confirmed 48 or 200 BPM grid survives intact. Ambiguous audio
can present alternatives. Report wrong half/double decisions, continuous
correct bars, downbeat F1 and manual corrections on slow, fast, swing, rubato,
6/8, pickup, dropout and changing-meter passages. Verify note identity through
export. [Tempo-floor study](https://arxiv.org/abs/2605.12287)

### R-03 · P0 · Audit source eligibility and test alignment failures

**Scope.** MQ-09, MQ-10 and T-R26-3/8. The dataset catalogue has been corrected.
Checking actual manifests, loaders and historical model lineage remains open.
A documentation error alone does not establish training contamination.

1. In `src/training/open_corpus_builder.py`, `corpus_schema.py` and
   `evaluation_manifest.py`, record purpose, source family, performance,
   take, microphone, label coverage, original hashes, permitted use and
   split. Reconcile the configured inventory with samples actually yielded
   on initial training, resume and model selection. Quarantine unknowns.
2. Keep [IDMT-SMT-Chords](https://www.idmt.fraunhofer.de/en/publications/datasets/chords.html)
   in synthetic chord evaluation. Exclude it from real technique training.
   Mask unsupported classes in [AG-PT-set](https://zenodo.org/records/10159492).
   Keep simultaneous microphone variants of [EG-IPT](https://zenodo.org/records/15205644)
   together. Report isolated-note classification separately from real-mix
   detection. Use [EGSet12](https://zenodo.org/records/11406378) as an
   amp-recorded single-player check only.
3. Freeze independently verified clean development examples. On disposable
   copies inject signed offsets around 35 ms, gradual drift, pitch and octave
   changes, duplicate and missing attacks, repeated or deleted bars and a
   same-title wrong performance. Include untouched controls. Keep seeds and
   exact edit locations hidden from the evaluator until scoring.
4. Compare global CQT lag, independent chroma and spectral checks and, where
   implemented, posterior DTW. Use the unrounded absolute lag ≤35 ms and
   z ≥2.2 at admission. Exercise exactly 35 ms, just beyond it and z just
   below 2.2. Test pitch and structure separately from timing. Require
   independent evidence for any repaired label. Preserve the original.
5. Report false admissions and false quarantines by error type and severity,
   residual timing error, masked spans and before/after eligible row counts.
   Check every auxiliary manifest and rebuild stale receipts after policy
   changes. [Controlled-corruption study in piano](https://arxiv.org/abs/2611.14443)

**Accept when** an independent reviewer can reconstruct every inclusion and
exclusion. Injected evaluation-only rows, split leaks, wrong performances and
altered artifact hashes cannot enter a fitting batch. Clean controls reproduce
their original decisions. Record residual blind spots and hold affected data
out until resolved. Recheck historical exposure before authorising MQ-13.

## Model and signal experiments

### R-04 · P1 · Compare beat decoders on identical activations

**Depends on** the timing fixtures and preserved grids in R-02. Start in
`src/audio/beat_meter_tracker.py`. Use [CASM](https://arxiv.org/abs/2610.09318)
as an optional decoder with its [activation interface](https://github.com/zhanh-he/casm-beat-tracking).

1. Store both frame-level beat and downbeat arrays before peak picking. Record
   checkpoint, frame rate, origin, logits or probabilities, channel reduction,
   preprocessing revision and audio digest. Verify units on a known click
   track and avoid converting probabilities twice.
2. On the same inputs compare the existing Beat This! path, CASM on raw
   activations, the R-02 multi-tempo selector and the best automatic result
   assisted by equal user taps. Keep assisted results in a separate column.
   Never route an alternative through a second legacy tempo clamp.
3. Reuse the R-02 material and include quiet introductions, tempo ramps and
   long breaks. Measure beat and downbeat F1, continuity, octave errors,
   wrong count-ins, edits per song, runtime and peak memory. Inspect failures
   by tempo band and meter. Save aligned click previews for blind comparison.
4. If the decoders still share a failure, compare the learned subdivision grid
   from [Explore This!](https://arxiv.org/abs/2610.14817) using its
   [released implementation](https://github.com/CPJKU/explore_this). Treat this
   as a different model comparison and record its own checkpoint and cost.

**Accept when** it improves the preregistered continuity target
without degrading event accuracy, slow or odd-meter performance, note times
or resource limits. Otherwise keep the existing selection and record the
failed cases. A missing optional backend must leave baseline operation intact.

### R-05 · P1 · Check disputed attacks against competing instruments

**Question.** Can a second separator distinguish a genuine guitar attack from
keys, saxophone, kick or vocal bleed? Use MQ-02 event IDs and MQ-05 role labels
to select examples. Link results to the ED-02 queue. The [Mega 53 release](https://github.com/ZFTurbo/Music-Source-Separation-Training/releases/tag/v1.0.21)
lists overlapping instrument estimates. Summing them can double-count sound.

1. Freeze the normal six-stem output from `src/pipeline/stages/separation.py`.
   Select disputed events and a random sample of unflagged controls before
   running a second model. Include quiet guitar, octave bass, piano unisons,
   guitar over a kick, compressed chords and late live passages.
2. Add an optional worker alongside `src/audio/separator_worker.py`. Group
   adjacent windows, pad both edges, preserve the stereo timeline and score
   only the unpadded selection. Cache evidence separately by source digest,
   sample interval, padding, preprocessing, configuration and weight hashes.
3. Compare onset timing, harmonic support and decay in the current guitar stem
   with the acoustic guitar, electric guitar and competing estimates. Present
   aligned audio and a reason for each flag. Preserve the original when an
   output is missing, late, ambiguous or unsupported. Require explicit review.
4. Blindly compare the existing review with the extra stems on identical
   drafts. Record wrong-role corrections, harmful deletions, missed unisons,
   precision on controls, review minutes and GPU seconds per confirmed fix.

**Accept when** reviewers correct more wrong-role events per minute within
the agreed compute budget, with no drop in confirmed guitar or Bass recall.
Require unchanged primary stems, note hashes and cache behaviour with the
option disabled. Reject any version that removes a note on stem energy alone.

### R-06 · P1 · Track each guitarist through changes of musical role

**Starting point.** `src/audio/lead_rhythm_separator.py` scores the left and
right candidates across a recording. [SpaIn-Net](https://arxiv.org/abs/2202.07523)
supports testing spatial cues on paired instruments in simulations. Real
mixes can change pan or place both players in the centre. Use MQ-05 examples
with independent player and role annotations. R-05 is optional.

1. Mark handovers and overlaps using `src/ml/structure_segmenter.py` and
   overlapping windows. Keep separate fields for anonymous source identity,
   musical role, time range, confidence and evidence. Allow an overdub, a
   shared part and an unknown source. Do not infer identity solely from pan.
2. Compare the current global assignment, independent local decisions and a
   sequence search combining spatial balance, timbre and continuity. Penalise
   implausible switches while allowing a verified solo handover. Preserve
   caller-supplied fused stems and avoid splitting an attack at a boundary.
3. Let the player label one short, clearly audible example per guitar and
   choose whether to follow a performer or a role. Bind anchors to source and
   timeline. Test a wrong anchor, undo, moving pan, an instrument entering
   after silence, centre collapse, unison and a switch back after a solo.
4. Align anonymous source labels once per song for scoring. Report false
   switches per minute, handover delay, wrong-role attacks, preserved attacks,
   timing drift and uncertain duration. Score the anchored and automatic runs
   separately. Audition seams blind and check both reconstructed parts.

**Accept when** false switches and wrong-role attacks decline at comparable
coverage without losing genuine entrances or failing MQ-05 transient checks.
Fall back to the fused passage on unresolved identity. Reject improvements
that depend on relabelling each window independently during evaluation.

### R-07 · P1 · Check local chart decisions against whole-song context

**Question.** Can [SheetSage2](https://arxiv.org/abs/2610.05336) help locate
missing melody, harmonic conflicts and unintended fills? Its [model card](https://huggingface.co/m-a-p/SheetSage2)
lists CC BY-NC 4.0. Review permitted use and dependencies before a local trial.
Use MQ-07 vocal references and ED-10 and ED-11 arrangements. Keep unauthorised assets
outside builds and preserve the existing workflow without this model.

1. Pin the inference code, model, parent model, adapter and runtime. Export
   timed vocal and instrumental melodies, chords, key, beats and section
   boundaries as a separate evidence file with recording and model digests.
2. Map events to source seconds and retain the model's score positions
   separately. Compare the existing `src/ml/vocal_pitch.py` contour and
   `src/ml/structure_segmenter.py` boundaries. Check offset and drift at the
   start, middle and end. Suppress comparisons across incompatible takes.
3. Offer candidate missing responses, repeated themes or chord alternatives
   with aligned loops. Flag transposition, octave differences and uncertain
   harmony. Keep intentional rests, original pitches, note timing, approved
   edits and the Authentic arrangement intact. A disagreement prompts review.
4. Compare unchanged drafts, melody cues alone and melody plus harmonic
   context. Include speech, a key change, repeated sections with alternate
   endings, instrumental solos, sparse vocals, rubato and silent controls.

**Accept when** the paired trial reduces missed melody or correction time
without increasing false fills, octave errors, speech notes or timing drift.
Report per-song changes, disputed chords and blind player preferences. Reject
timing changes caused by score quantisation. Verify the original revision
reopens unchanged after cancelling a proposal or losing the optional worker.

### R-08 · P1 · Preserve per-string bends, releases and vibrato

**Starting point.** The ridge calculation in `src/ml/technique_detector.py`
requires at least 220 ms, skips some nearby pitches and examines up to 1.5 s.
Compare it with a [FretNet-inspired continuous contour](https://arxiv.org/abs/2212.03023)
on fixed MQ-02 events. Keep MQ-10 technique classification constant in the
first comparison. Evaluate string-assignment errors separately with R-09.

1. Label string, fret, starting offset, bend onset, apex, release and vibrato
   on independent examples. Include short grace bends, pre-bend releases,
   double-stops, late vibrato, slides, sustained neighbours and clean unbent
   chords. Mark ranges with no reliable pitch evidence as unknown.
2. Estimate cents relative to the tuned fretted pitch across the complete
   sustain. Preserve the initial offset. Track competing partials and confidence
   by string, join long windows in absolute time and abstain on collisions.
   Compare the current ridge, a longer ridge and a string-conditioned estimate.
3. Preview each curve on the original recording. Test corrected copies through
   `src/ml/tab_note_utils.py` once, reopen exported `bnv` points and expand
   chords with `flatten_chord_notes()`. Compare at shared absolute timestamps.
   Check shortening at the next same-string attack and a release on another
   string. Retain unsupported details in the comparison report.
4. Measure median and tail cents error, onset, apex and release timing errors,
   false bends on adjacent strings, missed bends and reliable coverage.
   Review a blinded sample of ringing chords and bend-to-vibrato transitions.

**Accept when** contour and release errors improve at comparable coverage
without extra attacks, new neighbouring bends or changed unbent controls.
Reject curves outside their sustain or any export that changes another note.
Retain uncertain cases for manual review and preserve the baseline curve.

### R-09 · P1 · Calibrate string evidence and abstain on weak partials

**Starting point.** `src/ml/guitar_acoustics.py` estimates inharmonicity and
`src/ml/lead_tab_refiner.py` applies costs against fixed string curves.
The [few-sample study](https://robotics.ntua.gr/wp-content/uploads/sites/2/BastasKoutoupis_TablatureTranscription_ICASSP22_Paper.pdf)
motivates an instrument-specific experiment. Freeze MQ-06 pitches, attacks,
releases, tuning, capo and technique labels to isolate the string decision.

1. Expose usable partial count, competing harmonics, residual error and
   confidence per event through `src/ml/tab_note_acoustics.py`. Reject partials
   shared with simultaneous notes. Compare the existing estimator with a
   confidence-gated version that contributes no string preference when unsure.
2. Add optional calibration using one to three verified frets per string on
   the same instrument. Reserve separate phrases for evaluation. Bind the
   profile to instrument, tuning, strings, capo, signal chain and input hashes.
   Reject inconsistent anchors and invalidate stale cached measurements.
3. Compare fixed curves, confidence gating and gated calibration on acoustic,
   direct electric and separated audio. Include same-pitch alternatives,
   open strings, chords, distortion, altered tuning and an intentionally wrong
   instrument profile. Verify the uncalibrated path with no reference samples.
4. Report corrected and newly incorrect string decisions, exact tablature F1,
   confidence calibration, coverage and impossible transitions by instrument.
   Audition the resulting ED-12 fingering paths at target tempo. Keep personal
   fingering preferences separate from evidence of the recorded performance.

**Accept when** established gains extend to held-out phrases and survive the
uncalibrated comparison on unseen instruments for any shared rule. Preserve
sounding pitch, expression and protected events. If gains depend on an exact
instrument match, retain an opt-in profile only. Resetting the profile must
restore the original result and invalidate its derived suggestions.

## Arranging, editing and practice

### R-10 · P1 · Rank chord sequences using expert playing examples

**Starting point.** MQ-06 and ED-12 supply pitch-valid alternatives and player
comparisons. Use `compact_voicings` and `audit_sounding_grips` in
`src/ml/chord_playability.py`. [FretboardFlow](https://github.com/Marcel-Velez/FretboardFlow#dataset)
offers expert variations across 35 songs. Its quantised MIDI supports comparisons
of shapes and transitions. Measure timing against the actual performance.

1. Freeze chord boundaries, sounding pitches, melody anchors, tuning, capo,
   fingerboard limits, ringing strings and ED-03 locks. Preserve several valid
   expert paths per progression. Group all versions and transpositions of a
   song in the same split. Apply MQ-09 before fitting any learned ranker.
2. Compare the current choice, a deterministic path search and an optional
   learned ranking of the same candidates. Score movement against time available,
   common fingers that can stay planted, barre changes and early releases.
   Keep the next chord in view. Mark inferred fingers separately from observed
   string and fret positions.
3. Preview up to three distinct paths in context. Keep pitch changes, inversions
   and omissions that change the original voicing confined to explicitly approved
   adaptations. If no valid path exists, keep the source and explain the conflict.

**Decision.** Compare expert-path coverage in the top three, shifts per bar,
broken sustains and blind player preference at tempo. Include alternate endings,
held melody notes, fast barre changes and open strings across a capo change
between test takes. Require zero lock violations, lost authentic pitches or
impossible grips. Retain the existing choice if the advantage disappears on
unseen songs. Save the ranked paths, costs, player votes and round-trip diff.

### R-11 · P1 · Check lyric timing against multiple vocal sources

**Starting point.** Use ED-01 for one playback clock, MQ-07 for singing
references and ED-11 for the playable line. Keep `src/ml/feedpak_karaoke.py`
as the whole-song export gate. [An ISMIR alignment study](https://ismir2025program.ismir.net/lbd_412.html)
found that separator choice affects word alignment. Test this before trusting
one isolated vocal track throughout a song.

1. Freeze the authorised words, language, line order and independent word
   boundaries. Run the same aligner on the mix and two separately produced
   vocal estimates. Record model hashes, trims, sample rates and offsets.
   Include the current single-source alignment as the baseline.
2. Map all timings to recording seconds. Calibrate disagreement thresholds on
   development phrases. Mark unsupported languages, missing words, silence and
   unintelligible sections as unresolved. Keep repeated lines distinct by
   occurrence. Permit several notes per syllable and pitches without words.
3. Let the editor audition a disputed line, pin its start and end and rerun
   only that region. Preserve spelling, neighbouring timestamps, original
   pitches and manual locks. Preview a reversible patch. If only one source
   runs, label it explicitly and keep the existing manual timing controls.

**Decision.** Report median and p95 word-boundary error, missed words, false
alignments in silence, coverage and manual edits per verse. Test omitted lines,
repeated choruses, long vowels, backing singers, speech and noisy live vocals.
Require fewer corrections at matched coverage, no cumulative drift past an
omitted line and identical untouched events after save, reopen and undo.
Leave uncertain results advisory. Store timing deltas without publishing lyrics.

### R-12 · P2 · Audition an estimated individual note

**Starting point.** Extend ED-01 and ED-02 using `gui/src/audio/StemMixer.js`
and the guide in `src/audio/qa_renders.py`. [NoteSep](https://github.com/ben2002chou/notesep)
conditions the estimate on the supplied score. The implementation lists
AGPL-3.0. Review distribution terms before integration and keep the initial
trial optional, local and separate from the normal installation.

1. Expand chord children with `flatten_chord_notes()`. Translate the selected
   event and all overlapping notes to the aligned score with stable IDs, pitch,
   onset and release. Validate the published limits of 1.1–12 seconds and up
   to 96 notes. Ask for a narrower phrase if over capacity. Never silently
   discard overlapping notes or guess which member of a unison was intended.
2. Bind the estimate to the recording, stem, crop, complete score revision and
   model hashes. Align the 16 kHz mono output to the source clock. Compare the
   mix, actual stem, estimated note and synthesised guide at matched loudness.
   Invalidate the estimate after any relevant edit. Restore prior mixer state
   on cancel, timeout or unavailable assets.
3. Randomise listening trials with and without the extra estimate. Include
   genuine notes, invented pitches, shifted attacks, wrong releases and octave
   bleed. Have an independent reviewer establish the reference from original
   material before hearing estimates.

**Decision.** Measure correction time, false acceptance of planted errors and
missed genuine notes. Ship the control only if it saves time without increasing
either error rate. Label every estimate as score-conditioned. Exclude it from
automatic approval, reference labels and evidence that an attack occurred.

### R-13 · P2 · Follow a selected musician in performance video

**Starting point.** Add optional visual evidence to R-06 and MQ-05. Start with
the audio-only result from `src/audio/lead_rhythm_separator.py`.
[Who Plays What](https://arxiv.org/abs/2611.29411) reports same-instrument
results on orchestral material. Its [weights](https://huggingface.co/amaai-lab/who_plays_what)
are marked CC BY-NC 4.0. Evaluate electric guitar separately on approved local
material and record the terms of each required model.

1. Verify the recording and take. Establish audio-to-frame alignment at the
   start, middle and end of each continuous shot. Track offset and drift.
   Suspend visual guidance across cuts, occlusion, unreliable sync or absent
   frames. Preserve the audio-only result through each gap.
2. Let the player click a musician and confirm a short example. Track identity
   separately from Lead and Rhythm. Show the selected region and confidence
   over time. Require a new selection when a cut makes identity uncertain.
3. Compare audio only, audio plus motion, and optional visible hand-position
   checks inspired by [GuiFiR](https://github.com/kmu-ee-ailab/guifir_dataset).
   Use visible fret regions to flag ambiguous positions for R-09. Neither a
   hand pose nor a predicted label can establish a played attack by itself.

**Decision.** Use independently annotated handoffs, unisons and competing
guitars. Include frozen frames, shifted video, swapped players, cropped hands
and mirrored angles. Report role swaps per minute, wrong-player notes, missed
attacks, position corrections and usable coverage. Require gains over audio
alone on unseen performers and safe abstention on invalid controls. Disable
the visual path if it causes false edits. Keep source video and tracks local.

### R-14 · P2 · Predict practice difficulty from verified attempts

**Starting point.** Extend ED-13 through ED-15 with opt-in local feedback.
`PlayAlongScoreEngine` in `src/dsp/scoring.py` evaluates pitch and timing outcomes.
[An ISMIR player study](https://ismir2025program.ismir.net/poster_238) motivates
comparing player and song characteristics together. Separate a player's
declared preferences from measured performance.

1. Calibrate latency and check tuning and input quality. Associate each attempt
   with a verified chart revision, phrase, speed, setup and confidence. Exclude
   disputed charts, unreliable detections and dropout intervals. Keep a
   correction path for a player to mark a chart error and withdraw the attempt.
2. Estimate timing accuracy by tempo and pitch accuracy by passage. Add string
   crossing, reach, barre transitions and bend accuracy only where observed or
   independently confirmed. A matching pitch alone cannot identify the string
   used. Report sample support and uncertainty for each skill.
3. Compare song-only, player-only and combined predictions using earlier
   attempts to predict later, unseen songs. Keep repeats of one passage out of
   the test set when used for fitting. Offer a reason, practice loop or
   difficulty preview. Leave the original chart and tempo unchanged.

**Decision.** Measure error in predicted proportion of correct onsets, calibration
by skill and player-rated difficulty. Check sparse history, different guitars,
latency changes and inaccurate chart controls. Require improvement over both
baselines and independent player agreement before recommending adaptations.
Fall back to the song-only estimate when evidence is sparse. Test opt-out,
inspection, correction and deletion including derived scores. A reset must
reproduce a new profile. Never upload or reuse attempts for shared training.

## Development results and reproduction

14 December 2026. All 14 tasks remain open for qualification. Use
`python -m pytest -q --no-cov tests/audio/test_charting_regressions.py tests/ml/test_bass_transcriber.py tests/scripts/test_charting_study.py`
from the project environment for the regression subset. The probes below use
generated or supplied observations. They do not train models or approve charts.

- R-01. The two implementations now agree on 60 generated cases including
  both monophonic settings. Across 30 default cases, the previous public build
  emitted 1,605 events for 240 attacks and matched 206 within 25 ms. The shared
  implementation emitted 220 and matched 212, leaving 28 misses and 8 extras.
  All three rates pass the original eight-attack example. Investigate 75 ms
  spacing before changing split thresholds. Independent listening remains open.
- R-02. Translating a 17-beat grid no longer changes the count at the exact
  58, 70 or 185 BPM boundaries with the corresponding floor or ceiling.
  Use `track_beats_and_meter(..., raw_beat_times=taps, lock_pulse=True)` for a
  confirmed grid. Inspect `pulse_origin` in metadata. Automatic repair can still
  double 48 BPM or halve 200 BPM. Meter, downbeat and drift review remain open.
- R-03. Trainers check declared recording families and performers across splits
  and reject declared evaluation-only sources for training. Missing or aliased
  identities still need independent verification. Run
  `python -m scripts.charting_study corrupt` for 16 controls. Both checkouts
  returned the same report. Clean measured −17.41 ms. Drift, alternating
  offsets and both 80 ms shifts failed. The timing gate accepted a semitone
  shift, an octave shift, a duplicate and deleted or repeated bars. A −36 ms
  shift passed while +34 ms failed. Require separate pitch, completeness,
  take and local alignment checks before expanding the corpus. Do not
  compensate every recording by the measured synthetic bias.
- R-09. `src.ml.guitar_acoustics.measure_inharmonicity` reports the estimate,
  supporting partial count and dispersion when available. The scalar API
  remains compatible. Long inputs use at most 65,536 samples and a bounded
  FFT. A silent signal returns zero support. Do not infer a string from that
  result. Noise, competing harmonics and per-instrument calibration remain open.

## Running offline comparisons

Run `python -m scripts.charting_study STUDY input.json` with one study below.
Use seconds, zero-based strings and low-to-high open MIDI pitches. Store
reports locally. See [executable fixtures](../../tests/scripts/test_charting_study.py)
for sample payloads. None of the commands changes a chart.

| Study | Inputs and interpretation | Still needed |
|---|---|---|
| `pulse` R-04 | Supply `observed`, independent `reference` and optional named `decoders` arrays. Compares raw, repaired, both half-rate phases and doubled beats at 70 ms. | Cache common activations, run decoders and score bars. |
| `attribution` R-05–08 | Supply `events` with unique id, section and reference, and `runs` mapping each run to every event ID. A null reference denotes no attack. Use null predictions for abstention, {} for silence and objects for notes. Compare player, role, string and cents curves sampled at identical times. Inspect coverage with errors. | Freeze candidate union across runs, review competing instruments, track handoffs and compare actual whole-song and local estimates. Validate technique export. |
| `grips` R-10 | Give `open_midi` and ordered `chords` with time, pitches and optional exact string/fret lock. Compares up to three paths by motion, span and changed positions. | Learn costs from approved examples, handle sustained and articulated notes and run player comparisons. |
| `lyrics` R-11 | Supply occurrence `ids`, `tracks` keyed by source then ID with start/end pairs, and `tolerance_ms`. Missing estimates and wide spreads trigger review. | Align real stems and check repeated words, boundaries and coverage independently. |
| `audition` R-12 | Supply `audio`, `stem` and `model` SHA-256 strings, `crop`, `open_midi`, `arrangement` with explicit time, duration, string and fret, and flattened target `index`. Keeps overlaps and rejects ambiguous unisons. Negative relative onsets indicate carry-in. | Verify supplied hashes against bytes, adapt score coordinates, run isolated inference and test blind review. |
| `video` R-13 | Supply `limit_ms` and `shots` with start/middle/end offsets in `offset_ms`. Requires verified take, visibility, continuity, motion and selection for each shot. | Obtain verified annotations and test actual tracking under cuts and occlusions. |
| `practice` R-14 | Supply `opt_in` and one player's chronological verified attempts with setup, speed, song, time, correct, total and independent song_prior. First encounter per song is scored before updating history. Fewer than three prior attempts uses the song prior. | Verify upstream latency and chart checks, quantify uncertainty and test user controls before saving profiles. |
