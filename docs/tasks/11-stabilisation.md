# Phase 11 · Stabilise the audio workflow and Studio

[Task index](README.md) · [Operational tests](../testing.md) · [Deployment and release](16-17-operations-and-release.md)

These 13 findings still have open acceptance work as of 14 December 2026.
Each ID identifies one audit finding. The deployment plan reuses these checks.
Use a generated fixture for failure injection and cleared recordings for listening.
Record the actual build, recipe and output hashes for every successful run.

## Pipeline and review

### A02 · Verify cache identity across stages · P1

Candidate and AudioFret caches already verify additional inputs. Trace the remaining
MIDI discovery and external caches from lookup to consumption. Extend the receipt
pattern in `src/pipeline/stem_cache.py` with the original file digest, canonical
sample digest, sample rate, shape, channel order, preprocessing version, source
role, open pitches, capo, loop mode, actual weights, resolved settings and upstream
artifact hashes. Commit the receipt after verifying the complete output set.

**Accept when** a second identical request reuses the verified artifacts. Change one
field at a time, substitute a same-name MIDI, remove an output and interrupt a
write. Each affected stage must rebuild or stop with a reason. A lossless rewrap
may share sample-based work only after PCM equivalence and separate file checks.
Retain a hit/miss trace for every test.

### A05 · Bound long inputs and terminate owned work · P1

Exercise `chart`, Studio upload, worker dispatch and `chart-long` with 599.99,
600 and 600.01 second inputs, plus an unknown-length stream. Probe before allocating
the complete decode. Route inputs over ten minutes through the long workflow.
Bound unknown streams or reject them with a recovery instruction. Propagate a
progress deadline and cancellation through child processes, including log readers.

**Accept when** a stalled decoder and a child spawning a grandchild both stop within
the documented timeout and cleanup allowance. An unrelated process survives.
Resume with one missing export, altered hash or missing required review receipt.
Only verified complete segments may be reused. Compare stitched times at each seam.

### A06 · Prove exclusive accelerator ownership · P1

Inventory separation, transcription, training and review entry points. Require a
single owner, a positive capacity check and confirmed release before each change
of model. Record the lease, child identities and device memory before and after.
Run contention, probe failure, unavailable device, cancellation, failed cleanup
and worker death on supported hardware.

**Accept when** a second owner cannot start early, an ambiguous release blocks
handoff, and recovery cannot terminate another job. Where independent reviews
are requested, reject identical weights even when the display names differ.
Attach the device timeline and a successful subsequent clean run.

### A08 · Account for every requested review · P1

Freeze the requested passes with the draft. Give each eligible window a stable
ID, source range, input digest and outcome. Reconcile eligible, attempted,
reviewed, abstained, unavailable, pending and applied counts per pass. Preserve
the review evidence separately from the final decision. Mark legacy aggregates
as incomplete when the window history cannot be reconstructed.

**Accept when** disabled, partial, unavailable and complete reviews are distinct
in the CLI, API and UI. Remove one pass, duplicate a window, change the draft and
simulate a timeout. None may produce an approved delivery. Check the successful
path with `scripts/publish_reviewed_chart.py`. Report defect recall and review
time on blind samples in [Phase 12](12-13-musical-quality.md).

## Studio and export

### E09 · Recover upload, cancellation and recipe state · P1

Test the actual browser against the API. Use one submission identifier and
abort controller per attempt. Show the effective preset, inherited versus explicit
choices, formats and server validation errors. Reconnect to a known job by ID.
Fence stale completion handlers after reset. Keep an exportable draft on failure.

**Accept when** overrides → preset reset → GP5 includes the requested format and
FeedPak. Exercise a 422 before admission, disconnect after acceptance, cancellation
on both sides of acceptance, retry and late responses. Verify one job per accepted
attempt, correct terminal controls and no replacement of a newer draft. Save the
browser trace with credentials and media removed.

### E12 · Measure interchange losses independently · P1

Build a reference event list using expanded chord notes and effective tuning.
Export GP5 and MusicXML, remove tool-specific annotations and reopen in independent
readers. Include pickups, 6/8, meter changes, two releases in a chord, tied notes
across bars, same-string reattacks, bends and slides. Compare sounding pitches,
fingering, attacks, durations, tempo and technique flags. Audition the rendered
result against the reference at the beginning, middle and end.

**Accept when** supported events round-trip within a stated grid tolerance. Report
each quantization shift, omitted technique and changed tie per part in the export
result, CLI and Studio. A deliberately damaged tie must be detected. Check native
FeedPak precision separately and preserve the original when a conversion is lossy.

## Service and distribution

### S03 · Recover a specialist job from HTTP submission to download · P1

Distributed queue tests cover a different path from local Studio. Keep single-process
operation and explicit retry visible while adding a versioned request, durable
submission and attempt IDs, lease renewal, stale-worker fencing, result storage and
idempotent publication. Test with a real broker in an isolated namespace.

**Accept when** a client submits through HTTP, loses the connection, reconnects
and obtains exactly one validated result after worker death. Repeat before claim,
during inference and after output write but before acknowledgement. Exercise
same-name restart, cancellation, broker outage and graceful drain. A late worker
must never replace the winning result or revive a cancelled job.

### S06 · Reproduce separation in clean environments · P1

Use the isolated Windows CPU lock as a reference only. Build separate locked
Linux and CUDA environments, record interpreter and package versions, provision
the catalogue, configuration and model by digest, and exercise first use with
and without network access. Test `python -m scripts.qualify_separator` and an
authenticated upload through the built image without mounting source code.

**Accept when** each advertised profile reports the actual backend, produces six
expected stereo stems on the generated fixture, verifies frame counts and timeline
against the input, then reuses the cache. Missing assets must produce an actionable
preflight error or an explicitly selected fallback. Capture image digest, memory,
runtime, input and output hashes. A CPU fixture cannot qualify GPU playback quality.

### S07 · Match readiness checks to execution · P1

Derive doctor and API checks from the resolved recipe, interpreter and endpoints.
Report liveness, editor readiness, writable storage, scheduler capacity and each
model separately. Add an opt-in provider check using authorised credentials with a
minimal non-sensitive request. Redact secrets from logs and diagnostic bundles.

**Accept when** editor-only, separator-free, missing optional dependency, wrong
model, expired credential, unavailable endpoint and working configurations agree
with an actual request. Distinguish skipped or unverified checks from success and
ensure an optional outage does not block unrelated offline work.

### S08 · Exercise every installed profile outside the checkout · P1

Build wheels from a clean tree and inspect the inventory against declared
resources. In a fresh environment per supported extra, change to an empty
directory, clear source import overrides and run the documented commands. Check
workers, templates, presets, static resources, demo generation and validation.

**Accept when** core runs without ML imports, every advertised extra loads its
own helpers and the editor either serves packaged assets or explicitly directs
the user to the supported frontend build. Record dependency checks and commands
for each environment. Missing resources must fail the packaging test.

### S10 · Prove hosted verification on the candidate · P1

After S03, S06 and S08, separate CPU, GUI, broker fault, installed-extra,
built-image and controlled GPU checks. Record each job's trigger, revision,
platform, dependencies and artifacts. Ensure a pull request or an allowed branch
trigger actually exercises the candidate. Include host tests where supported.

**Accept when** each required lane has a passing hosted result for the exact
revision and the installed inventory matches the build. Record explicit exclusions
for profiles outside the release. A skipped, unavailable or untriggered lane
cannot qualify its profile. Retain failure logs and a clean retry.

### S04 · Bound job history and media storage · P2

Extend the offline metadata archiver in `src/pipeline/job_retention.py`.
Index owner, status and timestamps, paginate reads, set separate media and
metadata budgets and preserve deduplication receipts beyond the retry window.
Quarantine corrupt records with a visible cleanup hold. Make recovery reversible.

**Accept when** a 10,000-record fixture with one malformed record, pending cleanup,
an uncertain broker outcome and a live lease survives compaction under disk
pressure. Compare dry run with actual archival, restore the archived records and
check owner isolation, stable pagination, active leases and retained media hashes.

### S12 · Publish evidence for each advertised capability · P2

Generate the capability inventory from `python -m scripts.recipe_capabilities`
and attach dated results from S06–S10. Keep separate fields for implemented,
installed, successfully exercised, musically evaluated and eligible for promotion.
Link the build and model identities, reproduction command and reviewed evidence.

**Accept when** a fresh checkout can reproduce every claimed command for the
selected release profile. Changing the image or checkpoint invalidates the
affected claims. Missing measurements stay unknown. Link the updated inventory
from the roadmap and retain the previous release record for rollback.
