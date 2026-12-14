# Reproducing a promotion decision

Run `python scripts/check_holdout_promotion.py paired.json` in the project environment. For a portable checkout supply `--reserved-identities frozen.json` with the original frozen cohort. Keep evaluation material private. Run development comparisons before opening the reserved cohort.

The paired JSON needs distinct `baseline_id` and `candidate_id`, a case for each frozen archive with both score sets and a playability vote, plus four fields that bind the evidence to this evaluation.

| Field | Required value |
|---|---|
| `independence_receipt` | Path to an audit JSON with both IDs, `independent` set to true, and `archives` containing the sorted archive SHA-256 values |
| `listening_receipt` | Path to a listening JSON with both IDs, `blind` set to true, and `playability` mapping each archive SHA-256 to its paired vote |
| `independence_receipt_sha256` | Lowercase SHA-256 of the audit file bytes |
| `listening_receipt_sha256` | Lowercase SHA-256 of the listening file bytes |

Relative paths resolve from the paired JSON directory. Hash the final files after writing them. Moving just the paired JSON or changing line endings can break verification. The CLI verifies the evidence before applying the score gates. Calling `evaluate()` alone runs only the score checks. File hashes establish consistency. A reviewer still needs to establish the independence of the labels and the blind listening protocol.

## Reusing long-audio charts

Use repeated `--recipe-input` arguments with chart-long for every external checkpoint, tokenizer and configuration file. The manifest records paths and digests, Python source identity and selected dependency versions. Keep manifests private. Changed inputs invalidate chart reuse while matching segment WAVs can be reused. Existing manifests without this identity need a fresh chart pass. Undeclared external assets and remote model changes are outside this check. Use `--no-resume` when their identity is uncertain.
