# Golden evaluation corpus test data

[golden_corpus_manifest.json](golden_corpus_manifest.json) is a metadata template for an open, song-disjoint evaluation corpus. The manifest schema checks unique asset IDs, song IDs, track metadata, split names, licenses, SHA-256 digests, and filenames. URLs are optional. A song can have several assets in a single split. The schema rejects songs that cross train, validation, and test splits.

The manifest test exercises the schema and partition rules without downloading or verifying audio bytes. Install the development and ML extras before running these commands from the repository root. The manifest test imports the training module, which requires PyTorch.

```bash
uv run --no-sync pytest tests/training/test_gemma_dataset.py -k golden
uv run --no-sync pytest tests/audio/test_synthetic_bench.py
```

The audio test uses the deterministic [synthetic fixture generator](../tests/fixtures/synthetic_bench.py) to write test audio and annotations into pytest's `tmp_path`. Keep corpus recordings, generated charts, and other binary fixtures local. See [dataset building and training](../docs/training.md) for preparing evaluation data.
