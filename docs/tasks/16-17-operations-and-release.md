# Phases 16 and 17 — Operating and releasing the tool

[Task index](README.md) · [Stabilisation](11-stabilisation.md)

**Proposed work, 14 December 2026. Release remains on hold.** Each task describes
an extension or a qualification exercise. The checks below are acceptance criteria.
Close a task against a named build, profile and environment, with the test command,
result, skipped cases, evidence location, reviewer and any restrictions on use.

Prioritise the core and local editor. A GPU worker or hosted service needs its own
qualification. Resolve applicable blocking findings before releasing each profile.
Keep model promotion and any change to musical defaults subject to the separate
independent evaluation and player review in phases 12 and 13.

## Phase 16 — Consolidation and deployment

### OP-01 · P1 · Resolve each request once

Start with `src/pipeline/preset_loader.py`, `registry.py`, `chart_options.py` and
`scripts/recipe_capabilities.py`. Share the resolver across CLI, API, Studio,
batch callers and the readiness check. Persist the schema version, source digest,
duration, roles, preset, explicit overrides, requested review passes, device policy
and destinations. Distinguish requested, resolved and actually loaded backends.

- Test every registered preset, unavailable dependencies, unsupported options and short and long recordings through every supported entry point.
- Accept when equivalent requests yield the same plan digest, unsupported requests fail before inference and each permitted fallback records its reason. Route recordings over ten minutes through the long workflow.

### OP-02 · P1 · Establish durable musical identity

Use the phase 14 revision and editing requirements with the contracts in
`src/pipeline/contracts.py` and `replay_lineage.py`. Define stable recording, phrase,
event, revision and artifact IDs. Retain parent IDs for splits, joins and deletions.
Specify the time origin and sample rate for integer positions, tuning, capo, role,
pitch, optional fingering, expression, uncertainty and source. Keep the original draft.

- Test migration from an earlier schema, chord expansion, simultaneous unisons, repeated phrases, excerpt offsets and a revision with a removed part.
- Accept when untouched events retain their identity and musical content after import, editing, undo and export. Report every lossy conversion. Preserve the original if migration cannot be validated.

### OP-03 · P1 · Share stage implementations and retire duplicates

After OP-01 and OP-02, map every caller to the stages in `src/pipeline/stages/`.
Move one stage at a time behind typed inputs and results. Separate candidate
generation, fingering costs, optimisation and interval checks. Separate review
media preparation, decisions and patch application. Finalise sustains and bends
once and derive every format from that revision.

- Inventory duplicate trainers, analysis scripts, revision readers and time maps. Record callers and a replacement for each. Keep compatibility wrappers for supported commands.
- Compare effective options, decoded events, errors, review outcomes and export losses on frozen fixtures. For trainers compare a fixed seed, batch and optimisation step within declared tolerances.
- Retire a path only after parity or an explicitly reviewed difference. Revert the affected adapter on regression and preserve old checkpoint readers.

### OP-04 · P1 · Resolve immutable model bundles

After OP-01, extend the model inventory and existing activation mechanisms. Bind
each bundle to its source, redistribution status, preprocessing, runtime versions,
configuration and file hashes, compatible stages and independent evaluation record.
Resolve once per job and retain the exact selection across retries.

- Check an incomplete installation, corrupt file, incompatible runtime, unverified remote identity and interrupted activation. Expose unknown provenance to the operator and block any claim that requires it.
- Accept when the old selection survives a failed switch, active jobs keep their resolved assets and a fresh job after rollback loads the previous verified hashes. Keep unapproved weights out of distributions.

### OP-05 · P1 · Resume, cancel and retry work safely

After OP-01 through OP-04, extend `stage_checkpoint.py`, `job_store.py` and
`recovery.py`. Bind each attempt to its owner, stage version, inputs, plan,
actual models, outputs and digests. Verify outputs before writing the completion
record last. Check dependencies on resume. Separate computation, review,
technical validation, publication and player approval.

- Stop work before and after each stage commit. Test cancellation during native execution, an unreadable record, a changed stem, a changed reviewer and a failed destination copy.
- Accept when cancellation leaves no owned child behind, stale results cannot publish and a retry recomputes only affected descendants. A copy retry must perform zero inference. Preserve ambiguous attempts for explicit recovery.

### OP-06 · P1 · Coordinate GPU ownership

After OP-04 and OP-05, connect the existing GPU queue and lock to every inference
and review entry point. Record device, owner, attempt, capacity and lease expiry.
Release inference resources before starting a reviewer. Verify the next phase has
the required distinct model. Restore only a verified service displaced by the run.

- Exercise concurrent submissions, a busy or unidentified listener, out-of-memory failure, cancellation, lost ownership, worker death and failed restoration on supported hardware.
- Accept when incompatible phases never overlap, stale owners cannot write results and no unrelated process is stopped. A failed handoff must leave a visible recovery instruction and block unsafe continuation.

### OP-07 · P1 · Qualify service ownership and restart

The distributed queue has recovery tests. Keep local Studio specialist jobs on
one API process with explicit retry until their own recovery passes. For a hosted
profile, build on OP-05 and OP-06. Persist requests and enqueue IDs durably,
bound per-owner admission, renew leases and require the current attempt at commit.

- Run two workers and two authenticated users against a disposable service. Interrupt submission, lose the broker, deliver a job twice, restart the API and let an old worker return after reassignment.
- Accept when every acknowledged job can be located, no user can inspect another user's work, limits hold under load and at most one final revision is published. Drain to single-process mode if ownership becomes uncertain.

### OP-08 · P2 · Bound artifact storage and make recovery testable

After OP-02 and OP-05, extend the offline terminal metadata archiver in
`src/pipeline/job_retention.py`. Index histories by owner, date and state.
Store immutable artifacts by digest with access checks, reference tracking,
quotas and separate retention rules for rebuildable caches and reviewed revisions.

- Preview reclaimed bytes and affected references. Test two jobs sharing a stem, an active lease, a pinned review, a missing index entry, full disk and an interrupted archive operation.
- Accept when preview changes nothing, repeat runs are safe, referenced bytes survive and a restored revision verifies against its original digest. Disable reclamation on inconsistent references and rebuild the index from receipts.

### OP-09 · P2 · Expose operational and musical regressions

Extend `src/pipeline/telemetry.py` after OP-05. Build on existing stage durations,
job counts and peak GPU memory. Add queue age, occupied and reserved capacity,
retries, rejected stale attempts, cache outcomes, fallback reasons, cleanup backlog,
review coverage, abstentions and validation losses. Keep quality results tied to
the evaluated cohort and model version in reports. Use bounded metric labels.

- Establish cold and warm baselines for each profile. Record throughput, median and tail latency, memory and failure budgets before comparing candidates.
- Accept when a deliberately stalled worker, cache miss and skipped review can be distinguished from normal processing. Verify metric output excludes paths, credentials and recording or user identifiers.

### OP-10 · P2 · Provide a shareable diagnostic bundle

After OP-09, generate a local preview from an allowlist of build versions,
effective settings, stage times, dependency checks, fallback codes and validation
differences. Exclude raw logs, media, lyrics, model files, prompts, secrets,
personal paths and corpus identities. Let the operator inspect the archive.

- Seed nested exceptions, filenames and metadata with recognisable test secrets. Check every archive entry and its name, including malformed input cases.
- Accept when a maintainer can reproduce a synthetic failure from the report and public fixture, with zero seeded values disclosed and no automatic upload. Refuse export if validation fails.

### OP-11 · P1 · Test installations from clean machines

Use OP-01 and OP-04 to build a support matrix by operating system, runtime,
device and profile. Retain core wheel checks and the isolated Windows CPU
separator test. Build and pin Linux dependencies separately. Record the wheel
or image digest, native tools, driver, installed extras and model catalogue source.

| Profile | Required evidence from outside the source tree |
|---|---|
| Core | Install the built wheel, run help, inspect and validate generated packages, reject corrupt input and explain missing optional features. |
| Local editor | Load the built frontend without inference dependencies, edit and undo, export, reopen and compare the intended musical changes. |
| Local GPU | Verify assets, exercise separation, transcription, review and restart with OP-05 and OP-06. Check all expected stems, channels, durations and reuse. |
| Hosted service | Start the pinned image with persistent storage, verify readiness and authentication, upload an authorised fixture and exercise OP-07 across container replacement. |

Check an empty cache, a provisioned offline start, missing catalogue, invalid
credentials and an unavailable model. A supported setup must install without
undeclared checkout files and agree with its readiness report. Mark failing
combinations unsupported and retain the last working installation instructions.

## Phase 17 — Release and rollback

### OP-12 · P1 · Require evidence from the candidate build

Extend `.github/workflows/ci.yml` and `core-distribution.yml` with OP-11 profiles.
Check workflow triggers for the actual review and integration revisions. Run
fast affected-area tests during development. Before release, attach the full
results for the exact candidate and list skipped or unavailable environments.

- Include lint, typing, CPU contracts, frontend tests and build, installed distribution, applicable extension tests and disposable service recovery. Exercise clean upgrades from the previous dependency lock.
- Use provisioned runners for GPU and image checks. Keep credentials and model assets outside untrusted jobs. Record runner identity, versions and artefact hashes.
- Accept when an injected corrupt package, dependency conflict and interrupted worker each fail the expected check. A missing required lane keeps that profile on hold.

### OP-13 · P1 · Rehearse the complete release

After OP-12, select a declared profile and a clean target. Follow only its
published instructions. Use a generated fixture for structural checks and an
authorised performance for musical claims. Record inputs, revision, model hashes,
review receipts, validation results, timings, resource use and destination hashes.

- Rehearse interruption, resumption, a failed review and retry. Confirm only the exact approved revision passes the reviewed publication path. Preserve explicit drafts separately.
- Play the resulting chart in the target player. Check exposed, dense and late passages, rests, repeated notes, technique, synchronisation and physical playability. Log timestamps and unresolved issues.
- Accept when a second operator can reproduce the workflow and reports distinguish installation, execution, musical evaluation and default eligibility. Keep an untested capability out of release claims.

### OP-14 · P1 · Practise rollback and record the decision

After OP-13, prepare a release record for code, model bundle and deployment
configuration with separate approvals. Include supported profiles, distribution
permissions, known issues, migrations, compatibility, checksums, previous working
versions and operator instructions. Retain a verified backup before any migration.

- Simulate a failed upgrade and a quality regression. Stop new admissions, drain or safely suspend work, restore the compatible build, configuration and model selection, then verify stored revisions and run the profile smoke test.
- Accept when the prior release can resume service with no lost approved edits or duplicate publication. Record recovery time and compare it with the predeclared budget. Hold on any failed required check or missing approval.
- After a release, compare errors, queue age, memory, fallback frequency and musical regressions with OP-09 baselines. Record the rollback owner and thresholds before rollout.
