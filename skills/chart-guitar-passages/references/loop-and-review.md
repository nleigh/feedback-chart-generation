# Loop arrangement and chart review

## Choose the foreground part

- Preserve the audible build-up. Once the accompaniment repeats, compare the same time region in neighboring loop cycles and check the isolated vocal against the mix. Follow a confidently sung phrase across brief rests. Use the voice’s supported tail and hand back at a locally changing instrumental attack, even if the rest of the passage still resembles the loop.
- Compare uncertain vocal octaves on the same clock. Look for the lower fundamental and coherent partials, and compare the vocal stem with a backing control. A strong second harmonic alone can make the upper octave look plausible.
- Keep recording pitch separate from playable guitar pitch. For a suspected source-octave error, compare the reported source pitch and its lower-octave candidate against the same isolated vocal excerpt and mix. Short or weakly supported notes need listening even when the automated screen shows no warning. Check the phrase tail and handoff in the full mix.
- Treat supplied AI-generated GP and MIDI exports as arrangement ideas. Align the exact recording before comparing timing, and listen or inspect the source before copying a chord, rhythm or vocal contour. Two exports from one transcription are one reference. The normal charting path uses local stems and does not require a Songsterr export.

## Check grips that are actually sounding

- Count notes held across the start of a selection or a later attack. Test string occupancy and hand span across neighboring attacks before moving a note that is already ringing. Open strings do not consume fretting-hand span. Preserve exact pitches, onsets, sustains and technique positions for a fingering edit.
- Use **Prefer compact grips** (`--compact-grips`) for strict pitch-preserving stretch reduction, **Natural chords** (`--natural-chords` / `scripts/review_feedpak_grips.py --scope natural` / Chart Studio **Naturalize Chords**) to revoice crossed or high-open chord shapes to common open/CAGED/jazz grips and simplify physically impossible ($\ge 3$-note, $> 3$-fret) octave-doubled or close-voiced clusters while keeping already-clean in-box CAGED barres (e.g. 8th–12th-fret rock barres `x-10-12-12-12-x`) intact, and **Audit QA Plan** in Chart Studio to seek to remaining flagged grips. When no acceptable guitar fingering is found for keys-led passages, review the audio and publish a separate keyboard-to-guitar arrangement preview so the original part remains available for comparison.
- Check that chord names and diagrams are tied to the actual fretted grip. Preserve deliberate arpeggiation, repeated attacks and important bass motion when simplifying. Use the omitted attack timestamps from the keyboard preview to direct review.

## Keep review evidence attached to the chart

For an approved excerpt, compare the source digest, selected arrangement and expanded events with the version the player heard. Check any notes already ringing at the start and the first new grip after the selection. Reopen the final package and compare the full approved interval, including the last release. Recheck [packaged timing](../../../docs/frontier-review.md#check-the-packaged-recording) and [handoffs between parts](../../frontier-chart-review/references/passage-checks.md#loops-alternating-leads-and-joins).

- Compare the same recording excerpt with both guides at the same gain. Include any notes already ringing at the comparison boundary. Use the exact FeedPak and packet ID when compiling downloaded answers. An unanswered window and an explicit abstention mean different things.
- Give visual reviewers canonical event IDs, string and fret, effective tuning, and explicit sounding notes. Derive MIDI and pitch names in code and require exact coordinate readback. Use FeedBack frames for display and spatial context. A completed request, a plausible description or a screenshot alone does not verify a musical finding.
- Route wide grips to a geometry audit and pitch or register disputes to acoustic checks and listening. In a paired development test, Gemma read every coordinate correctly and detected the same wide grip with and without audio. With audio it also issued incorrect keep verdicts on the known octave error and possible early handoff. Keep these cases pending until the relevant evidence has been reviewed.
- Recheck source audio, tuning, capo, notes and techniques before packaging. FeedPak frets are capo-relative, keeping fret zero as an open string. Bend samples in FeedBack `bnv` use seconds since onset. After a sustain is shortened, keep the curve inside the playable note interval.
- Record package validation, player load, playback, listening and hands-on play separately. Verify which arrangement was selected, seek to a section and listen through the first handoff. A generated chart, local model invocation or prepared Frontier packet leaves any unperformed review pending.

For repository-specific model and deployment details, use `AGENTS.md` and `docs/models-and-qa.md` in the charting project.
