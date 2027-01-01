---
name: frontier-chart-review
description: Review a FeedBack guitar or bass chart against the recording, investigate timing or fingering, compare arrangement revisions and record a digest-bound Frontier session review. Use when a player requests musical review or a chart has a pending Frontier packet. Respect local-only and skip-review choices.
---

# Frontier chart review

When the user requests musical review, use the current session unless they choose another mode. Honour local-only and skip-review requests. A packet lists places to investigate. Only a reviewer who has inspected the evidence can complete a review. Read the [passage checks](references/passage-checks.md) and the [receipt instructions](../../docs/frontier-review.md).

## Establish the task

1. Identify the exact recording, export, arrangement, requested difficulty and whether editing is authorised. Keep the original and any unsaved draft. Follow a player timestamp first.
2. Use only material the user has made available for this review. Keep provider keys, recordings and notes out of commits. Never invoke an external provider without explicit consent. If the user requires local processing, use a local reviewer and leave any unavailable review pending.
3. Inspect the chart report, packet and final package. Record the SHA-256 of the package you actually inspect. Work in seconds from packaged audio. Relate the source and player clocks by matching several attacks, accounting for count-in, cuts, looping and changes of speed.
4. For alternate editions, match the take by ear at the opening, an interior phrase and the ending. Write down which clock leads, by how much and over which interval. Repeat this check on both sides of cuts before carrying a correction across versions.

## Check the packaged recording

Read the [timing report](../../docs/frontier-review.md#check-the-packaged-recording) for the exact export. Compare attacks in the mix and available stems where the measurements disagree or have weak coverage. Check a passage reached by seeking again from an earlier playback position. Investigate a display-only discrepancy separately from the chart.

For long recordings, verify that the mix and each relevant stem cover every chapter, including the quiet return after a break. Listen before each chapter marker for the first pitched pickup. Track held notes and overlapping parts across joins. Record missing audio or inconclusive sections explicitly.

## Listen, compare and revise

- Map the whole performance before correcting the opening. Mark verse returns, solos, sparse breaks, changes in harmony, handoffs and the ending. Compare an exposed passage, a dense passage, a late passage and both sides of joins. Revisit first guesses after hearing later variations.
- Compare the mix and available isolated stems. Audition a rendered guide against the same audio. Distinguish what you heard from tab-only deductions and uncertain instrument assignments. If unable to hear the audio, record that limitation and avoid claims of musical accuracy.
- Expand explicit chord children with `flatten_chord_notes()`. Check attacks, releases, string, fret, tuning, capo, expected pitch, slide targets and bends. Compare positions across the whole run, including sounding lower notes. Keep validated pitches fixed when trying another position.
- For a faithful part, preserve performed silence. For a playable mix, follow the featured phrase through its landing. For a sung melody, keep original register information for comparison and document each playable octave shift. Compare the individual and mixed parts independently.
- Use footage of the same take, when supplied, to distinguish plausible string choices. Match a visible attack with the audio first and sample both sides of a shift. A montage may show a different performance. Record any obscured fingers or cuts. Never infer exact fingering solely from fretboard geometry.
- For a review-only request, leave the chart untouched. For authorised edits, change one musical issue at a time, replay the same passages and check for changes elsewhere. Keep recording-specific decisions with the chart.

## Close the review

Reopen the final export, validate it and repeat the comparison with expanded events. After edits, check the first and last changed attacks, notes ringing across the boundaries, the next grip and every arrangement that shares the phrase. Verify that untouched parts and audio stayed intact. If the bytes changed, repeat the timing check and review that revision before recording a receipt.

For each edition and part, describe what you heard, what you inferred from the tab, limitations, proposed changes and any playtesting still needed. Do not claim playback or player approval you did not observe. Use the session command in the receipt instructions and verify the saved digest. Leave genuinely unreviewed work pending.
