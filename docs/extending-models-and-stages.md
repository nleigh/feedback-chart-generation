# Extending models and stages

Follow the [specialist workflow](../src/pipeline/song_workflow.py) into the [stage runners](../src/pipeline/stages). Backends implement the [stage protocols](../src/pipeline/contracts.py) and register lazy factories against the [pipeline registry](../src/pipeline/registry.py). The CLI's `list-models --json` and Studio's capabilities endpoint show the IDs available to select.

## Register and select a plugin

An installed Python package can advertise a zero-argument factory under the `feedback_chart_generation.plugins` entry-point group. Give each entry a `stage.id` name, where the stage is `ingestor`, `separator`, `pitch_transcriber`, `corroborator`, `fret_decoder`, `technique_classifier`, or `exporter`.

```toml
[project.entry-points."feedback_chart_generation.plugins"]
"pitch_transcriber.my-guitar-model" = "my_chart_plugin:create_transcriber"
"exporter.my-format" = "my_chart_plugin:create_exporter"
```

Select an installed plugin by ID in a YAML file passed to `chart --pipeline-config`. For in-process integration tests, register factories on an isolated `PipelineRegistry` and use `use_pipeline(config, registry)` around the existing `chart_song()` call. The registry loads a plugin only when a run selects it.

```yaml
stage1_backend: my-guitar-model
corroborator: "off"
exporters: [feedpak, my-format]
```

## Data passed between stages

| Data | Contract |
| --- | --- |
| Audio and stems | The specialist workflow prepares a 44.1 kHz mix and reads audio as float32 PCM. Stem adapters typically hand off paths to aligned WAV files. Preserve channels for role separation and carry the sample rate through each handoff. Resample at the model boundary when needed. For example, [TART Stage-1](../src/ml/tart_stage1.py) expects 16 kHz. Keep times in seconds on the original song timeline. |
| Pitch candidates | Carry onset, duration, and sounding MIDI pitch (`midi` where used by the adapter). Adapt names and units at the boundary and retain note roles and confidence where the backend supplies them. |
| Guitar notes | [CanonicalNote](../src/models/chart.py) uses `t` and `d` in seconds, `string` from 0 (lowest) to 5 (highest), and `fret` from 0–24 relative to the capo, within the playable physical fret range. `expectedMidi` is the effective open-string MIDI pitch including tuning and capo, plus the capo-relative fret. `techniques` is a list of flags. `bend_points` are ordered absolute-time `{t, v}` samples within the note, with `v` in semitones. |
| Beat grid | [build_beat_grid()](../src/formatting/chart_serializer.py) emits `{time, measure}` entries in seconds. Downbeats use measure numbers beginning at 1. Other beats use `measure: -1`. |
| Song sections | [Section detection](../src/ml/chart_arrangement_enhancer.py) emits `{name, number, time}` dictionaries. `time` is the start in seconds and `number` counts occurrences of the same section name from 1. |

Call [flatten_chord_notes()](../src/models/chord_events.py) when reading a FeedPak arrangement to include notes stored as chord members. Use [normalize_note_coordinates()](../src/models/chart.py) when accepting note dictionaries with legacy coordinate aliases.

## Add a stem separator

1. Use the [Demucs adapter](../src/ml/demucs_runner.py) or [RoFormer adapter](../src/audio/multimodal_stem_fusion.py) as the entry point reference. Keep model imports and checkpoint loading inside the adapter's inference path. Resolve checkpoints with [src.config](../src/config.py).
2. Return a mapping of available stem IDs to aligned audio paths. Preserve stereo timing and channel relationships for lead/rhythm isolation. Supply the real available stems so downstream code can handle missing roles. Preserve caller-provided fused guitar and use the phase-safe mono helper when a later model needs a single channel.
3. Connect the adapter to separator selection in the [workflow](../src/pipeline/song_workflow.py). Add a choice to the [single-song CLI](../src/pipeline/chart_song_cli.py) and [long-audio CLI](../src/pipeline/chart_long_audio_cli.py) if exposing it there. Release the model and its GPU allocations before QA.
4. Check frame count, sample rate, alignment, missing roles, and an out-of-phase stereo fixture. Listen to the isolated instruments on held-out recordings before changing shared defaults.

## Add a pitch transcriber or corroborator

1. For a primary detector, follow the input preparation and time alignment in [TART Stage-1](../src/ml/tart_stage1.py) and the [TART runner](../scripts/tart_transcribe.py). For corroboration, follow the [MuScriptor and YourMT3+ dispatch](../src/ml/muscriptor_transcriber.py).
2. Translate model frames or MIDI into song-time events. Preserve the instrument or arrangement role and retain probabilistic evidence if the downstream stage uses it. Check the input sample rate, any model latency, and chunk-boundary behavior on a known transient before integrating.
3. Wire the choice into Phase A. Feed primary evidence into fret decoding. Feed corroboration into the existing refinement path with its matching and evidence rules. Preserve the shipped route and the legacy [GuitarTabCRNN contract](../src/models/crnn_contract.py).
4. Test timing, pitch, duplicate attacks, and empty input. Compare the baseline and candidate on the same held-out recordings using the [promotion gate](training.md#unseen-recording-promotion-gate).

## Add a fretboard decoder or technique classifier

1. Start at [run_phase_a_guitar_refinement()](../src/ml/phase_a_pipeline.py), the [Viterbi decoder](../src/ml/lead_tab_refiner.py), or the [neural technique head](../src/ml/neural_guitar_heads.py). Pass effective open pitches, physical fret limits, and capo through the adapter.
2. Keep sounding pitches and onsets stable during revoicing. Resolve same-string sustain conflicts, and preserve supported technique flags and absolute-time bend points. Test a capoed chord, carried notes, and a bend with a release.
3. Return the refined events to the [shared note finalizer](../src/ml/tab_note_utils.py) before exporting. Finalize playable sustains and bend curves once. The FeedPak serializer clamps short sustains against the next same-string attack and writes onset-relative `bnv` bend samples. Reuse that shared result for notation and difficulty levels.

Keep Phase A inside [CrossProcessGPULock](../src/utils/gpu_lock.py). Release PyTorch models and allocator memory before optional local QA, and stop any native inference server launched by the workflow in a `finally` block.

## Add a chart exporter

1. Take the finalized notes, beat grid, sections, tuning, capo, and metadata as inputs. See [MusicXML](../src/ml/chart_arrangement_enhancer.py) and [GP5](../src/formatting/gp5_exporter.py) for examples. Keep format-specific coordinate conversion inside the exporter.
2. Add the writer where the [workflow](../src/pipeline/song_workflow.py) publishes artifacts. For an edited chart, start with [Studio's export path](../src/studio/chart_studio.py). Use the shared beat and note-name helpers for FeedPak `beats` and `noteName` fields.
3. For FeedPak, reuse the [manifest builder](../src/formatting/manifest_builder.py) and [validated package writer](../src/ml/tab_note_utils.py). The writer calls [validate_package()](../src/packaging/validation.py) before atomic publication. Keep YAML alias-free with `_NoAliasSafeDumper` and respect the validator's 64 MiB document limit. For other formats, validate a temporary artifact with the format's reader before publishing.
4. Round-trip a small chart with chord members, sections, capo, repeated same-string notes, and a bend curve. Verify notes and timelines against the input arrangement and preserve existing `chart_report.json` keys if adding an output path.

## Cache keys and model provenance

Hash the actual input audio, checkpoint weights, adapters, and any input MIDI used by the stage. Include the backend and revision, preprocessing and inference settings, and the cache contract version in its identity. Use [file_sha256() and canonical_sha256()](../src/models/crnn_contract.py) for file and structured identities. A checkpoint can change at the same path, so a filename or model alias alone cannot identify a cached result.

Record output digests and verify them before accepting a cache hit. Recompute on identity or digest mismatch, and publish a receipt only after outputs are complete. The [verified TART cache](../scripts/tart_transcribe.py) and [corroboration cache](../src/ml/muscriptor_transcriber.py) show the existing receipt and identity patterns.

For each new checkpoint used to generate a chart, add a [ModelProvenance](../src/models/feedpak_manifest.py) record to the manifest's `model_provenance` list with `model_name`, `model_version`, lowercase `checkpoint_sha256`, and `runtime`. Include `adapter_sha256` where applicable and use the supported qualification status backed by validation evidence. Keep the same checkpoint identity in the run report so a maintainer can trace a published chart to its inputs.

[Architecture](architecture.md) · [Format contracts](packaging-and-formats.md) · [Training and evaluation](training.md)
