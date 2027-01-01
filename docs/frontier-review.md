# Frontier review

## Choose the reviewer

When you request musical review without naming a reviewer, the assistant uses the current session. Choose the CLI mode explicitly when charting. Only select an API provider if you want to share chart evidence with that provider.

| Choice | CLI flags | What happens |
| --- | --- | --- |
| Skip | `--qa-mode none` | Skip model review. |
| Local | `--qa-mode local` | Use the configured local QA services. Check the endpoint addresses and provision local models first. |
| Current session | `--qa-mode frontier` | Prepare a packet and leave review pending. No automatic API submission, even when credentials exist. |
| Named API | `--qa-mode frontier --frontier-provider openai` | Send numeric chart evidence to the chosen provider. Requires the runtime extra. |
| Local and Frontier | `--qa-mode both` | Run local QA and prepare a pending Frontier review. An explicit API provider opts into external submission. |

A session can itself be hosted. Share only material you have permission to use with that reviewer. For exclusively local work, keep the input and models on your own machine and do not send files to a hosted assistant.

## Review a recording in the current session

From a source checkout with the charting models installed, run

```bash
feedback-chart-generation chart song.wav --work-dir work --qa-mode frontier --frontier-provider session
```

Open `work/chart_report.json`. Use the reported FeedPak path, the SHA-256 under `qa_completion` and the review packet. Open [the skill](../skills/frontier-chart-review/SKILL.md) in an assistant that can read the relevant files. A suggested request is

> Use $frontier-chart-review. Review the exported guitar and bass parts against the recording. Compare repeated grips, releases, melody and handoffs. Record evidence and uncertainty. Leave the chart unchanged.

An assistant without audio access should identify tab-only observations explicitly. A reviewer with the recording can listen, compare stems, inspect available footage and document the exact passages. The skill is Markdown and works as a manual checklist too.

## Check the packaged recording

Inspect `timing_sync` in the chart report or Frontier packet. Compare its `feedpak_sha256` with the final package. For an edited export, run the check again from the checkout using the project Python environment.

```bash
python -m src.pipeline.timing_sync song.feedpak --output work/timing-final.json
```

For a known cut, append `--join 125.4` using the actual time in seconds from the start of the packaged audio, including any count-in. Repeat `--join` for each cut in that file. The command writes a separate report and leaves chart events and review receipts unchanged.

- **Read the sign.** Lag is audio time minus chart time. A positive lag means the chart leads the sound.
- **Compare the evidence.** Look at broadband transients and pitched attacks for each part. Listen to flagged minutes, the beginning and end, and both sides of joins. A drum hit can dominate the mix while the guitar enters later.
- **Check coverage.** For `partial` or `inconclusive` results, find exposed attacks in the unresolved sections. If the check is `unavailable`, record the reason. A successful command can still return a report that needs review.
- **Test a suspected shift.** Compare several attacks before moving any events. A gradual drift, a step at a cut and a constant offset require different corrections. If only a short seek sounds wrong, play through from earlier and compare the same passage.

Use the [passage checks](../skills/frontier-chart-review/references/passage-checks.md) to investigate repicks, handoffs, loops and fingering. The measurements alone cannot establish musical accuracy.

## Record a session review

Save the actual assessment as UTF-8 JSON. Replace the illustrative values below, including the 64-character lowercase digest. Use seconds from the packaged audio.

```json
{
  "reviewer": "Session reviewer",
  "feedpak_sha256": "REPLACE_WITH_THE_REVIEWED_PACKAGE_SHA256",
  "verdict": "revise",
  "findings": [
    {"time": 12.4, "role": "bass", "evidence": "One audible attack spans two chart notes.", "action": "Compare the second attack with the isolated stem."}
  ],
  "limitations": "No live playtest."
}
```

Use 1–40 findings for the supplied lead, rhythm or bass parts. The verdict can be `playtest`, `revise` or `abstain`. Record a checked passage even for a successful review. Validate the package and record the assessment with

```bash
feedback-chart-generation validate song.feedpak
feedback-chart-generation review song.feedpak --work-dir work --session-review review.json
```

The command checks the digest, arrangement and time range. It saves a receipt and updates a matching pending chart report. For a revised package with a different digest, review its final bytes and use a new work directory for a standalone receipt. Review completion means an assessment was recorded. Read the verdict and limitations separately. A Frontier receipt alone cannot attest local model coverage or hands-on playback.

## API review

Select `openai`, `gemini` or `anthropic` and configure the corresponding `OPENAI_API_KEY`, `GEMINI_API_KEY` or `ANTHROPIC_API_KEY` outside Git. Model overrides are `OPENAI_QA_MODEL`, `GEMINI_QA_MODEL` and `ANTHROPIC_QA_MODEL`. Verify access with your provider. Requests can incur charges.

```bash
feedback-chart-generation review song.feedpak --work-dir work --provider openai
```

The adapter submits numeric note rows for one lead, one rhythm and one bass part when available (standard filenames take priority over variants) and available numeric attribution measurements. It excludes song titles, paths, audio, lyrics and footage. A score can still identify a composition. API findings are tab analysis and cannot confirm what an instrument played. Missing credentials, oversized requests and incomplete responses fail without marking the pending report complete.

## Long recordings

Use `chart-long` for recordings longer than ten minutes. Review each part against its own package, work directory and clock. Listen through each split in the source and compare it with the end of one package and the start of the next. Include pickups before chapter markers and quiet returns after announcements. Check whether each relevant stem still contains audio there.

Run `feedback-chart-generation chart-long recording.wav --work-dir work --verify-complete` again after recording the receipts. A changed report, export, plan or receipt can invalidate verification. Older manifests without the new hashes need regeneration. Use a fresh work directory to preserve the original exports.
