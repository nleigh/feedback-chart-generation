# FeedBack Chart Studio

The React frontend has three views. The job view uses [App](src/App.jsx), [FileDropzone](src/components/FileDropzone.jsx), and [PipelineVisualizer](src/components/PipelineVisualizer.jsx) to submit local recordings and follow charting progress. [Chart Studio](src/ChartStudio.jsx) opens finished arrangements in an [interactive tablature canvas](src/components/InteractiveTabCanvas.jsx). The [training dashboard](src/TrainingDashboard.jsx) reads `/metrics.json` when the trainer's metrics file is available to the frontend.

## Run and build

Install the runtime extra and Node.js using the [CPU Studio walkthrough](../docs/first-chart.md#edit-and-export-in-studio-on-a-cpu). To chart uploads, install the ML extra and the selected model files. From the repository root, run the backend in one terminal.

```bash
uv run --no-sync feedback-chart-generation serve --host 127.0.0.1 --port 8000
```

In another terminal, start Vite. Open the URL printed by Vite, usually `http://localhost:5173`. The [dev proxy](vite.config.js) forwards `/api` requests to FastAPI at `http://127.0.0.1:8000`.

```bash
cd gui
npm ci
npm run dev
```

From `gui/`, run the frontend checks and build the production assets.

```bash
npm run lint
npm test -- --run
npm run build
```

To serve those built assets and the API on one port, stop the dev servers and run this from the repository root. Open `http://127.0.0.1:8000`. `make gui-build` followed by `make run-gui` provides the same setup.

```bash
uv run --no-sync feedback-chart-generation studio --port 8000
```

## Edit and export a chart

1. **Open an arrangement.** Submit an authorized recording from the job view or place an existing `.feedpak` under the checkout's `output/` directory in a local single-user session. Open **Chart Studio**, refresh the chart list, and choose the chart and arrangement. Transcription jobs require the specialist model runtime.
2. **Listen against the tab.** Select a stem such as guitar, bass, drums, vocals, or minus-one backing when the package includes it. Playback and seeking track the tab timeline. Studio auditions one selected stem at a time. The tested Web Audio [StemMixer](src/audio/StemMixer.js) helper supports synchronized mixing of multiple decoded stems for future UI integration.
3. **Select and edit.** Click a note, Shift-click to extend the selection, or drag across the canvas to select a time range. Use the edit controls to choose a pitch-locked string/fret voicing or apply a fret-box anchor. Layer markers identify rhythm build (`R·`), bass build (`B·`), and vocal melody (`V·`).
4. **Review grips.** Generate a QA plan to locate overlapping notes on the same string or wide grips, including notes still ringing from earlier attacks. Click a flagged timestamp to inspect it in context.
5. **Export.** Use **Validate & Export .feedpak** to write a validated package. Then download the FeedPak or the MusicXML tablature returned with the export. The package round trip carries capo and bend curves through the editor.

### Choose a pipeline preset

Expand **Pipeline Preset & Models** on the upload view. **Default (Studio Quality)** uses the standard charting route. **Fast Draft** skips corroboration. **Demucs Draft** uses six-stem Demucs and skips corroboration. **Full Band** enables automatic drum, piano, and karaoke tracks when the audio supports them.

Override the separator, pitch detector, or corroborator by selecting a model for that stage. Select **Preset default** to inherit the preset's choice again. Add or remove supplemental exports such as MusicXML or GP5. Upload jobs include a FeedPak so the Studio can open the result. The QA selection above the upload stays explicit for every preset. See the [checkpoint and runtime downloads](../docs/getting-started.md#model-downloads-and-verification) for the selected backends.

## API and authentication

Same-origin requests are the default for both Vite's proxy and the single-port deployment. To use a separate API origin, set `VITE_API_BASE` in the frontend environment before starting Vite or building the app, for example `VITE_API_BASE=http://127.0.0.1:8000`. Set the server's `CORS_ORIGINS` to include the frontend origin. Vite embeds `VITE_*` values in the client build.

When the server sets `API_AUTH_REQUIRED=true`, configure its `API_TOKEN` and enter that token into the app's token field. The UI stores the token in browser `localStorage` under `feedbackApiToken` and sends it in the `Authorization: Bearer …` request header.

| Routes | UI integration |
| --- | --- |
| `POST /api/process` | Submit an audio upload with metadata and chart options. |
| `GET /api/pipeline/capabilities` | Get built-in presets, registered model and format IDs, and local readiness. |
| `GET /api/jobs/{job_id}/progress` | Stream job progress using server-sent events. |
| `GET /api/jobs/{job_id}/artifact` | Download a completed job's FeedPak. |
| `GET /api/studio/charts` and `GET /api/studio/charts/{chart_id}` | Discover charts and load arrangement state. |
| `GET /api/studio/charts/{chart_id}/stems/{stem_id}` | Fetch a stem for playback. |
| `POST /api/studio/charts/{chart_id}/edit` and `POST /api/studio/charts/{chart_id}/qa-plan` | Apply an edit or build a grip review plan. |
| `POST /api/studio/charts/{chart_id}/export` and `GET /api/studio/charts/{chart_id}/download` | Validate the edited chart, return MusicXML, and download the new package. |

[FastAPI routes](../src/api/server.py) · [Studio backend](../src/studio/chart_studio.py) · [Security and deployment policy](../docs/security-and-rights.md)
