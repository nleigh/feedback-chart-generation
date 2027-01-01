# Packaging & Export Formats

## FeedPak v2 Container (`.feedpak`)

FeedPak is the primary output container consumed by the FeedBack player and Chart Studio. Each `.feedpak` is a deterministic, validated ZIP archive containing:

- `manifest.yaml` (and optional `manifest.json`) — Song metadata (`title`, `artist`, `album`, `duration`, `tuning`, `capo`), stem inventory, arrangement list, and SHA-256 `ModelProvenance` records. Built with `_NoAliasSafeDumper` (no YAML anchors/aliases).
- `arrangements/*.json` — Compact JSON tablature arrangements (`lead.json`, `rhythm.json`, `bass.json`, preview arrangements, and 5-level Dynamic Difficulty tiers).
- `stems/*.wav` / `*.ogg` — Separated instrument stems, composite minus-one backing tracks, and hover previews.

### Wire & Playability Invariants

- **Chord & Note Flattening**: Simultaneous chords serialize via `templates`, `chords`, and `handshapes`. Downstream consumers **must** call `flatten_chord_notes()` (`src/models/chord_events.py`) rather than reading only top-level `notes`.
- **Beat Grid & Note Names**: `src/formatting/chart_serializer.py` always emits 1-indexed `"beats"` (`build_beat_grid()`) and `"noteName"` so player measure/fret labels render accurately.
- **Shared Sustain & Bend Finalization**: Playable sustain intervals (clamped against subsequent same-string attacks) and explicit bend curves (`bnv`) are finalized once before export so `.feedpak`, Dynamic Difficulty tiers, and MusicXML exports share identical coordinates and physical positive frets.
- **Pre-Publication Validation**: `write_validated_feedpak()` and `create_feedpak()` enforce `validate_package()` and `validate_string_intervals()` (`MAX_DOCUMENT_BYTES = 64 MiB`) before atomically publishing the archive.

## MusicXML & Guitar Pro Exports

The MusicXML exporter writes the lead part. Studio can also export an edited
four-string bass or six-string guitar part. The GP5 exporter writes multiple
parts to one Guitar Pro 5 file. Both exporters reopen staged output before
replacing an existing file. Unexpected changes to pitch, attack count or ties
stop publication. Keep the FeedPak for the original note times and techniques.

### Reading conversion reports

In Studio, expand **GP5 conversion** or **MusicXML conversion** on a completed
job. The CLI saves the same measurements under
`export_diagnostics.gp5.interchange` and
`export_diagnostics.musicxml.interchange` in `chart_report.json`.
Each report includes the SHA-256 of the exported file. A report is specific to
that revision.

Within each part, events are numbered from 1 after expanding chord notes and
sorting by attack. String 0 is the lowest string. The `changes` list shows how
the score differs from the source. Positive `attack_shift_ms` or
`release_shift_ms` means later playback. A missing technique appears in
`omitted`. Timing measurements use the score's event clock. Check playback
separately in your preferred notation editor.

| Format | What the report measures |
| --- | --- |
| GP5 | The reader reconstructs attacks and tied releases at the file's integer tempo, aligned to `origin_s`. A 32nd-note slot at 120 BPM spans 62.5 ms. Reattacks can shorten earlier notes, and an attack that cannot fit is reported with a reason. |
| MusicXML | The reader checks standard pitch, fingering, duration and tie elements independently of source-time annotations. Each quarter note has four divisions. At the default reference tempo of 120 BPM, each division spans 125 ms. |

### Meter and technique limits

The FeedPak timeline and notation retain pickups and explicit time signatures.
For a confirmed grid, pass `lock_pulse=True`, the pulse times and every bar
start in `locked_downbeats` to `track_beats_and_meter()`. Set
`locked_beat_unit=8` to count eighth notes, including bars of up to 12 pulses.
The tempo is expressed in quarter notes per minute. An eighth-note pulse every
250 ms in 6/8 therefore gives 120 BPM. A partial last bar keeps its active
signature.

Both exporters link a slide when the next attack on the same string reaches
the requested fret, including fret zero. They allow the 1 ms reattack gap
used in a FeedPak. GP5 also requires adjacent grid positions and an unsplit
source beat. GP5 can represent a bend on an unsplit beat if the curve spans
the note and its points fit 12 position intervals and quarter-tone steps.
MusicXML records the bend amount. A `bend_curve` omission means the detailed
curve timing was lost.

### Independent playback checks

With Node.js and the Python test environment installed, install
`@coderline/alphatab@1.9.0` in a disposable Node project. Set
`FEEDBACK_ALPHATAB_MODULE` to its absolute
`node_modules/@coderline/alphatab` directory, then run
`python -m pytest tests/formatting/test_independent_interchange.py`.
These optional checks compare generated fixtures in a separate reader,
including meter changes, pickups, independent chord releases, slides and
pitch bends. The reader may simplify a curve even when the saved points
round-trip exactly. Run
`python -m pytest tests/formatting/test_native_interchange.py` to check
the FeedPak event clock and bend endpoints independently.
