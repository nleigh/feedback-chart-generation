# Production readiness

[Open tasks and acceptance checks](tasks/README.md) · [Delivery plan](../ROADMAP.md#delivery-plan--14-december-2026)

## Local evidence from 14 December 2026

This is an experimental source distribution. Use a separate output directory per recording and recipe. Keep the original audio and the unedited package. A structurally valid chart still needs listening and playing.

From a source checkout, run `python -m scripts.recipe_capabilities` in the project environment to see validated preset selections. A null backend is deferred to runtime. A null qualification field means there is no attached measurement. Registration checks the configuration and does not load weights. Run the doctor command in the [setup guide](../README.md) on the target machine before inference.

| Capability | Implemented | Installed | Exercised locally | Musical evaluation | Eligible for a default change |
|---|---|---|---|---|---|
| Core CLI | Yes | Temporary installation | Distribution smoke tests | N/A | N/A |
| Studio edit and export | Yes | Source checkout | Python fixtures and frontend tests | Pending player review | N/A |
| Built-in recipes | Registered | Models unverified | Configuration tests | Pending independent recordings | No |
| Isolated separator | Yes | Windows CPU lock | Six stereo stems and repeat cache check on a generated fixture | Pending musical assessment | No |
| Queue recovery | Yes for distributed workers | Local test service | Redis recovery tests | N/A | N/A |

## Running safely

- Run one API process for local Studio specialist jobs. Interrupted local jobs need an explicit retry. Distributed worker recovery covers the separate queue. Preserve job records when troubleshooting. A corrupt history can prevent admission.
- Build Studio from the source checkout. A working CLI installation does not imply a built web frontend or installed model extras.
- For an isolated separator, set `SEPARATOR_PYTHON` to an absolute interpreter path visible to the process. Provision the matching separator package, model and configuration there. An unset value uses the current interpreter. A subprocess boundary alone does not resolve dependency conflicts. Check input and output digests, channels and durations before accepting a new environment.
- If an edit reports a string conflict, change the proposed fingering or release time. Export refuses overlapping notes. Studio recovers edits from session storage in the same browser tab with the same credentials, arrangement and source digest. Export work before closing the tab. Storage limits or disabled browser storage can prevent recovery.
- Keep pending and failed reviews out of the player library. An explicitly unreviewed export is a draft. Review the exact final bytes after any edit.

## Before release

Rebuild from a clean checkout, run the CPU and service suites, build the image and upload an authorized fixture using authentication. Record the commit, resolved recipe and actually loaded weight hashes, peak memory, timings, output hashes and recovery result. Repeat with a stopped worker and an unavailable model. Check the exported chart in the target player. Evaluate attacks, rests, role attribution, expression and playability on unseen recordings before changing any defaults. These live and musical checks remain open.

## Isolated Windows CPU test

Use Python 3.11 and install the hashed dependency list into a separate environment. Leave the main environment unchanged. From the checkout, with the SW model and matching configuration already provisioned, run the following in PowerShell.

```powershell
uv venv --python 3.11 scratch/sep-env
uv pip install --python scratch/sep-env/Scripts/python.exe --require-hashes -r configs/separator/windows-py311.txt
$env:SEPARATOR_PYTHON = (Resolve-Path scratch/sep-env/Scripts/python.exe).Path
& .venv/Scripts/python.exe -m scripts.qualify_separator
```

The upstream package can fetch its model catalogue on first use. The check generates a four-second input, uses temporary copies of local assets, verifies the six outputs against the input timeline and repeats the request to test reuse. It does not measure transcription accuracy. Do not use the Windows lock for a Linux image.

## Review and retention

After a restart, Studio can recover a finished job when the saved output
checkpoint, FeedPak, requested companion scores and conversion reports
still agree. An interrupted job without verified outputs can require manual
cleanup. Check its status before submitting the audio again.

If a damaged receipt blocks archival, stop the service and preview
`python -m src.pipeline.job_retention JOB_DIRECTORY --quarantine NAME`
with the affected receipt filename. Inspect the reported digest before
adding `--apply-offline`. Use `--undo-quarantine NAME` to preview a reversal.
Keep the original evidence until the job has been reconciled.

Run `python -m scripts.publish_reviewed_chart --help` to publish an approved final revision. The plan contains the relative feedpak, report and requested local or frontier receipt filenames, their matching fields suffixed with `_sha256`, the reviewer and the decision `playtest`. Pass the independently recorded plan digest. Local evidence must name the model, identify the package digest, have no unresolved cases and cover all requested passes. A report of observed counts alone does not qualify.

With the service stopped, `python -m src.pipeline.job_retention JOB_DIRECTORY` previews old terminal metadata eligible for archival. It keeps at least 100 recent settled records per owner and skips pending cleanup. Add `--apply-offline` to move those records into the archive. No audio or chart artifacts are removed.
