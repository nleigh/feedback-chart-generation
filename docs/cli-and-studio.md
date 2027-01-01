# CLI & Interactive Chart Studio

## Unified CLI (`feedback-chart-generation`)

The core wheel includes both charting argument parsers and supports long-audio planning with local media tools. Full transcription still needs the provisioned specialist runtime described in [Getting Started](getting-started.md).

Installing the package exposes the `feedback-chart-generation` entrypoint with subcommands for charting, long-audio splitting, serving, diagnostics, and archive validation:

```bash
# Inspect Python, native tools, and specialist checkpoint readiness
feedback-chart-generation doctor

# Validate one or more .feedpak containers (works in minimal core install)
feedback-chart-generation validate output/my_song.feedpak

# Chart a single song (<= 10 minutes) via the V10 specialist workflow
feedback-chart-generation chart "path/to/song.wav" --title "Song" --artist "Artist"

# Split and batch-chart long recordings (> 10 minutes: live sets, concerts, albums)
feedback-chart-generation chart-long "path/to/live_set.mp3" --title "Live Set" --artist "Artist" --plan-only
feedback-chart-generation chart-long "path/to/live_set.mp3" --title "Live Set" --artist "Artist"

# Start the FastAPI backend server on 127.0.0.1:8000
feedback-chart-generation serve --host 127.0.0.1 --port 8000
```

Legacy top-level batch flags (`--audio`, `--input_dir`, `--output_dir`) remain supported for orchestrator batch workflows.

## Pipeline presets and exporters

`chart` and `chart-long` accept `--preset default|fast|low_vram|full_band`, `--pipeline-config path.yaml`, and `--exporters feedpak,musicxml,gp5`. The local YAML overrides the built-in preset. Explicit flags override both. Run `list-models --json` to see registered IDs and local readiness.

```bash
uv run --no-sync feedback-chart-generation list-models
uv run --no-sync feedback-chart-generation chart "path/to/song.wav" --preset full_band --exporters feedpak,gp5 --qa-mode none
uv run --no-sync feedback-chart-generation chart-long "path/to/session.wav" --preset low_vram --exporters musicxml --qa-mode none
```

Fast Draft uses native Kong pitch detection and Viterbi without AudioFret. Demucs Draft uses the same route with Demucs and shorter Kong windows. Full Band enables automatic drum, piano, and karaoke arrangements and includes GP5. See the [package downloads](getting-started.md#model-downloads-and-verification) for optional runtimes and the [plugin guide](extending-models-and-stages.md) for custom model IDs.

## Specialist Song Charting Options (`scripts/chart_song.py`)

Key options when charting via `feedback-chart-generation chart` or `python scripts/chart_song.py`:

- Choose `--separator auto|roformer|demucs|stem_fission|none`. The automatic choice prefers BS-Roformer-SW and falls back to `htdemucs_6s`. [Stem Fission Large](stem-fission.md) requires separate setup and only runs when selected.
- `--lead-rhythm-sep auto|on|off`: Stereo azimuth & co-panned Lead-vs-Rhythm guitar isolation.
- `--corroborator auto|muscriptor|yourmt3|off`: Secondary neural AMT corroborator (`auto` uses role-aware `MuScriptor-Large` LoRA when installed, with `YourMT3+` fallback).
- `--melody-mode adaptive|instrument|vocal`: Controls vocal-to-guitar melody following (`adaptive` preserves loop-build intros, carries confident vocal phrases over stable accompaniment, and yields to active instrumental attacks).
- `--compact-grips`: Opt-in exact-pitch revoicing to tighten wide fretboard stretches across ringing notes and nearby attacks.
- `--qa-mode none|local|frontier|both`: Select optional post-transcription QA review (`none` skips LLM/VLM passes).
- `--sync-feedback`: Copy the validated package to the local FeedBack library. Frontier and combined reviews defer copying until all requested reviews are complete and the verdict is `playtest`. For session review, add `--sync-feedback` to the `review` command with the original work directory and unchanged package.

## Long Recordings (> 10 Minutes)

Never feed >10-minute recordings directly into single-song transcription. `chart-long` (`scripts/chart_long_audio.py`) probes audio via `ffprobe`, splits on embedded chapters, `--timestamps` tracklists/`.cue` sheets, `ffmpeg silencedetect` gaps, or fixed 4–8 minute intervals, and runs each segment in an isolated subprocess with resumable state in `long_audio_manifest.json` (`--plan-only`, `--split-only`, `--parts "1-3,7"`).

## Interactive Chart Studio (`make run-gui`)

Build Studio, then launch the UI and API on the same port. For example, open `http://127.0.0.1:8765` after running:

```bash
make gui-build
feedback-chart-generation studio --port 8765
```

Inside **Chart Studio** (`gui/src/ChartStudio.jsx` + `src/studio/chart_studio.py`), you can:
- Upload audio or open generated `.feedpak` packages.
- Audition synchronized multi-stem audio (`guitar`, `bass`, `drums`, `vocals`, minus-one backing).
- Click/drag notes, switch pitch-locked string/fret voicings, inspect layer badges (`R·` rhythm, `B·` bass, `V·` vocal), run deterministic grip audits, adjust capo/bends, and export schema-validated `.feedpak` archives.

## Recovery and review

Studio keeps the random submission ID in tab storage. After a connection loss or reload, it requests the job status without retransmitting the recording. If recovery fails, check job history before starting another job. A repeated submission ID must match the same audio bytes, filename and options for the same owner. This protection operates in one local API process. A new upload starts a separate request. Use a single worker for local admission.

Reload the same tab to recover draft notes, anchors and undo/redo history.
Use a named snapshot to return after restarting the browser or renaming the
package. Snapshots use the current browser profile and site. Restore them
against the same owner, package contents, arrangement, capo and tuning.
Export important work before clearing site data or switching devices.

Select 3–64 consecutive attacks, then choose **Pin and compare repeats**.
Seek to each match and review its timing and string changes. Tick the
repeats you want to edit. Applying the selection keeps the pitches and
timing of each matching passage. Inspect the pulse, pickup and first full
bar before export. Review the GP5 or MusicXML conversion report for
shortened, omitted or shifted events.

When QA is enabled, inspect `timing_sync.json` beside the chart report.
To check an existing FeedPak with the runtime dependencies installed, run
`python -m src.pipeline.timing_sync chart.feedpak --output timing.json`.
Add `--join 120` to inspect a cut two minutes into the packaged audio.
Listen to the flagged passages before moving notes. The check leaves
the chart untouched, and inconclusive passages still need review.

See [Frontier review](frontier-review.md) for session and API choices, the JSON format and the review command. For the experimental bass attack refinement, set `RS_BASS_REATTACK_REFINEMENT=1` in the charting environment. Compare isolated repicks and ringing notes before adopting the result. The setting participates in long-recording cache identity.
