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

- **MusicXML 4.0 (`src/ml/chart_arrangement_enhancer.py`)**: Exports standard 6-string guitar tablature MusicXML for external notation editors (MuseScore, Guitar Pro).
- **GP5 (`src/formatting/gp5_exporter.py`)**: Exports Guitar Pro 5 binary tablature files from generated arrangements.
