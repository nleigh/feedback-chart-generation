# Phases 14 and 15 — Editing, arrangements and practice

[Task index](README.md) · [Stabilisation](11-stabilisation.md)

[R-10 to R-14 · Chord paths, vocal timing and player tools](12-15-charting-research.md#r-10--p1--rank-chord-sequences-using-expert-playing-examples)

**Proposed backlog.** Every task below is open. P1 covers correctness and the
core review workflow. P2 adds convenience and player choices. The dependencies
name the evidence needed before a feature can be accepted.

Chart Studio already opens packages, mixes stems, loops a region, edits notes,
checks grips, previews difficulty levels and supports undo. Start with
`gui/src/ChartStudio.jsx`, `gui/src/audio/` and `src/studio/chart_studio.py`.
The AI Editor, selectable Voice, arrangement variants and highway add-ons are
separate trials. Check which components exist in the target build. Keep desktop
and remote integrations optional and report unsupported combinations explicitly.

For each task, save the build and host versions, source and revision hashes,
selected part IDs, recipe, test results and remaining failures. Keep recordings
and player feedback local. Use synthetic fixtures for repeatable regressions
and separately record listening and playing results on unseen performances.

## Phase 14 — Find, hear and correct mistakes

### ED-01 · P1 · Compare revisions on one timeline

- Resolve the recording, excerpt, manifest part IDs, trims and stem offsets
  before comparison. Refuse unrelated takes. Flag uncertain alignment
  and require a verified offset before presenting timing differences.
- Use one playhead for the original mix, isolated role, click, chart guide
  and proposed take. Support instant A/B, pitch-preserving slow playback,
  count-in and a loop with adjustable context before and after the selection.
- **Accept when** a known impulse fixture stays within one audio render block
  at the start, middle and end after seek, speed change, A/B and repeated loops.
  Report device latency separately. Test missing stems and removed parts.

### ED-02 · P1 · Review the next doubtful phrase

- After ED-01, combine deterministic checks, model uncertainty and reviewer
  disagreements. Group overlapping alerts for the same passage. Identify
  missed attacks, false repeats, ringing notes, wrong roles and awkward grips.
- Jump to the loop with a reason and supporting evidence. Let a player mark
  a timestamp, accept, correct, dismiss, defer or record uncertainty. Preserve
  the queue across restart and invalidate stale proposals after edits.
- **Accept when** every action resolves to the same audio, revision and part
  after reload. Compare confirmed errors per minute with sequential review.
  Sample unflagged passages at random to measure misses by category.

### ED-03 · P1 · Explain edits and protect approved passages

- Record each added, moved, shortened, revoiced or removed note with its old
  and new values, stable identity, reason, evidence and originating operation.
  Group chord members, techniques and bend curves into reversible changes.
- Allow locks on a part, passage or individual event, including an approved
  rest. Enforce locks at patch application for manual, bulk and automated edits.
  Show conflicts and require an explicit unlock before changing protected music.
- **Accept when** undo, redo and reopen reproduce event and lock state exactly.
  Include simultaneous unisons, deleted notes, a sustain across a lock boundary,
  stale requests and a batch containing both allowed and forbidden edits.

### ED-04 · P1 · Regenerate selected bars or phrases

- After ED-01 and ED-03, resolve the range against the saved beat map. Supply
  read-only context on both sides to the selected stage. Preview the resulting
  patch with independent approval for unrelated changes.
- Treat crossing sustains, slides, chords and ties as complete events. Surface
  any required range expansion for approval. Refuse a stale base revision.
- **Accept when** outside events, locked passages, other parts, audio and tempo
  map retain their hashes. Cancellation, timeout and a rejected proposal leave
  the draft intact. One undo restores the entire approved patch.

### ED-05 · P2 · Apply corrections to selected repeats

- Build on ED-03 and ED-04. Match a pinned example by pitch intervals,
  rhythm and section. Show every candidate and its differences before applying
  a change. Permit one occurrence to override a shared chord name or voicing.
- **Accept when** a test riff with an alternate ending, transposition, extra
  pickup and changed inversion preserves each deliberate variation. Report
  missed and spurious matches. Unselected and locked occurrences must survive.

### ED-06 · P1 · Recover drafts across sessions and host upgrades

- Exercise Studio in a real browser and test each supported desktop adapter.
  Test upload interruption, reconnect, cancel, retry, late responses and preset
  changes. Show the effective recipe and the job that owns each result.
- Migrate older history on a copy. Test part switches, save, restart, renamed
  files, changed tuning, repeated part names and large dense arrangements.
  Distinguish host undo from extension history when a part switch resets undo.
- **Accept when** no late result replaces a newer draft, a restored snapshot
  creates one reversible action, and ambiguous identities require reconciliation.
  Record host versions tested and the recovery path for unsupported versions.

### ED-07 · P1 · Validate assisted listening and proposed edits

- After ED-01–03, compare unchanged drafts, listening alone and listening with
  spectral evidence and highway images. Include dense chromatic lines, bass
  repeats, sustained chords and correct passages. Freeze target IDs first.
- Exercise local chat, image removal, follow-up changes, comparison of up to
  three takes and selective approval. Keep a manual packet available. Test a
  live API only with explicit authorisation and a preview of transmitted data.
  Evaluate a direct coding-assistant integration as a separate opt-in trial.
- **Accept when** malformed or out-of-range answers cannot mutate a draft.
  Report pitch and exact fingering F1 at 25 and 50 ms, false additions, lost
  correct notes, technique changes, review time and player decisions per song.
  Keep simulated requests distinct from verified live responses.

### ED-08 · P2 · Consolidate the chart library

- After ED-06, group saved revisions by recording identity. Show available
  arrangements, chart warnings, review coverage, model versions and outstanding
  local drafts. Filter by unfinished work and reopen the selected revision.
- **Accept when** identical titles on different recordings stay separate,
  missing media is visible, and a rebuilt index returns the same revision and
  review state. Mark unknown versions and unreviewed charts explicitly.

### ED-09 · P1 · Verify delivery and restore a specific revision

- Use ED-03 and ED-06 to connect a saved revision to selected parts, review
  coverage, export warnings, validation results, file hashes and destinations.
  Show generated, validated, copied, reopened and player-verified independently.
- **Accept when** a failed copy can be retried without inference or duplicate
  installation. Restart after partial delivery, move the input and corrupt a
  destination. Detect the mismatch and restore a verified revision without
  overwriting unrelated files. Compare the reopened music with the approved edit.

## Phase 15 — Choose and practise a playable arrangement

### ED-10 · P1 · Compare Authentic, Play-along and Voice

- After ED-01 and ED-03, offer separate views on the same recording. Keep
  Authentic unchanged. Mark each borrowed line with its stem, confidence,
  register shift and reason for inclusion or suppression. Allow gap exclusions.
- Check true rests after ringing notes, competing instruments, speech, live
  bleed and intentional silence. Let Play-along abstain when evidence is weak.
  Keep adaptations out of transcription reference scores and training data.
- **Accept when** the Authentic package retains its digest, no fill overwrites
  an active riff, and omitted fills leave the original events intact. Record
  melody coverage, attribution errors, false speech notes, absolute playability
  warnings and blind preferences on unseen studio and live recordings.

### ED-11 · P1 · Play the singer’s line and retain original pitches

- Use ED-10 to distinguish a selectable Voice guitar arrangement, a passage
  copied to a named guitar and a pitch-only review track. Keep original pitches
  available for audition. Preview every octave change and require a choice.
- Check detector comparisons against independent annotations. Include silence,
  speech, repeated vowels, backing singers and live stems. Check timed lyrics,
  notes without words and several notes on one syllable by ear. Show where a
  host can display words only. Keep whole-song lyric approval separate.
- **Accept when** edits survive whole-song detection, export and reopen.
  Verify all original pitches, approved shifts, capo, held strings and fret
  limits. Play fast transitions on a 21-fret guitar and complete a desktop
  playthrough. Record missed attacks, awkward shifts and lyric timing errors.

### ED-12 · P1 · Compare playable fingering paths

- After ED-03, offer pitch-preserving alternatives across a phrase. Compare
  open and barre shapes, shifts, stretches, finger assignments, ringing strings
  and whole-part capo options. Show diagrams and audition transitions in context.
- **Accept when** every retained sounding pitch and technique is accounted for,
  impossible grips are flagged, and the player can decline all choices. Test
  inversions, sustained chords and full acoustic arrangements with real players.

### ED-13 · P2 · Generate and compare difficulty variants

- Use ED-10 and ED-12 to define beginner, intermediate and advanced variants.
  Preserve melody anchors and rhythmic accents. Offer separate controls for
  ornaments, chord density and reach. Preview optional Rhythm and Bass support.
- **Accept when** each variant has its own revision and list of omissions.
  Compare melody retention, timing, required stretches, transitions and player
  ratings against the source. Reject reductions that remove protected material.

### ED-14 · P2 · Give players control over personal preferences

- After ED-12, let players choose preferred positions, maximum reach, chord
  shapes and techniques. Explain whether “easier” means less movement, fewer
  notes or simpler grips. Scope preferences to a session, song or local profile.
- **Accept when** opt-in decisions and discard reasons can be inspected,
  corrected and cleared. A fresh profile reproduces the baseline. No local
  preference changes someone else’s chart, training set or shared defaults.

### ED-15 · P2 · Practise flagged passages

- From ED-01 and ED-02, turn a timestamped player comment or flagged phrase
  into a practice loop. Provide pre-roll, count-in, adjustable boundaries,
  a tempo ceiling and a player-controlled rule for increasing or reducing speed.
- **Accept when** the loop stays aligned through meter changes and tempo ramps.
  Pause, seek, retry and exit restore the expected transport state. Reopening
  a comment selects the correct revision. Practice never modifies chart timing.

### ED-16 · P2 · Display optional playing guidance

- After ED-12 and ED-15, add independent toggles for suggested fingers and
  hand positions. Check interaction with note-name modes, phrase-aware framing,
  tuning and capo. Preserve the unmodified highway when overlays are disabled.
- **Accept when** live desktop tests cover narrow and ultrawide windows,
  dense chords, open notes, repeats and fast shifts. Record frame times,
  clipped labels and player readability. Verify settings after restart and
  clean removal on a host without a compatible overlay API.

## Completion evidence

Attach a task-specific regression result and a short evaluation report to each
completed item. Record unsupported hosts, inconclusive comparisons and missing
player verdicts as open work. For a shared default change, use the independent
musical evaluation and promotion criteria from phases 12 and 13.
