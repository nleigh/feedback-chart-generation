import ConversionReport from './ConversionReport';
import { useState, useMemo, useEffect } from 'react';
import { PIPELINE_STAGES, LEGACY_STAGES } from '../constants/pipelineStages';

const MODEL_STAGE_LABELS = {
  separation: 'Separation',
  pitch_detection: 'Pitch detection',
  fretboard_voicing: 'Fretboard voicing',
  corroboration: 'Corroboration',
  transcription_reuse: 'Transcription cache',
};

function ReviewImage({ url, name }) {
  const [source, setSource] = useState(null);
  useEffect(() => {
    const controller = new AbortController();
    let objectUrl;
    const token = window.localStorage.getItem('feedbackApiToken');
    fetch(url, { headers: token ? { Authorization: `Bearer ${token}` } : {}, signal: controller.signal })
      .then((response) => { if (!response.ok) throw new Error('Image unavailable'); return response.blob(); })
      .then((blob) => {
        if (controller.signal.aborted) return;
        objectUrl = URL.createObjectURL(blob);
        setSource(objectUrl);
      }).catch(() => {});
    return () => { controller.abort(); if (objectUrl) URL.revokeObjectURL(objectUrl); };
  }, [url]);
  return source ? <a href={source} target="_blank" rel="noreferrer"><img src={source} alt={`Review sheet ${name}`} className="qa-thumb" /></a> : <span>Loading review sheet…</span>;
}

export function PipelineVisualizer({
  status,
  workflow = 'legacy',
  qaMode = 'none',
  onDownloadFrontier,
  onDownloadRhythmListening,
  onDownloadKeyboardListening,
  onDownloadVocalOctaveListening,
  currentStep,
  events = [],
  errorMessage,
  jobId,
  sourceName,
  onCancel,
  onReconnect,
  onDownload,
  onReset,
  selectedStageId,
  onSelectStage,
  heartbeat = null,
  qaWindows = [],
  qaImages = [],
  report = null,
  checkpoints = [],
  replayable = false,
  onReplay = null,
  apiBase = '',
}) {
  const stages = workflow === 'specialist' ? PIPELINE_STAGES : LEGACY_STAGES;
  const qa = report?.qa_completion;
  const modelStages = Object.entries(MODEL_STAGE_LABELS).filter(([key]) => report?.model_summary?.[key]);
  const [viewMode, setViewMode] = useState('graph'); // 'graph' or 'list'
  const [now, setNow] = useState(() => Date.now());

  useEffect(() => {
    if (status !== 'processing' && status !== 'uploading') return;
    const interval = setInterval(() => setNow(Date.now()), 5000);
    return () => clearInterval(interval);
  }, [status]);

  const stageMatches = (stage, step) => {
    if (!step) return false;
    if (stage.id === step) return true;
    if (stage.aliases && stage.aliases.includes(step)) return true;
    return false;
  };

  const currentStepIdx = useMemo(() => {
    const idx = stages.findIndex(
      (s) => s.id === currentStep || (s.aliases && s.aliases.includes(currentStep))
    );
    return idx >= 0 ? idx : 0;
  }, [currentStep, stages]);

  const getStageState = (stage, idx) => {
    const isThisStep = stageMatches(stage, currentStep);
    if (stage.id === 'qa') {
      if ((qa?.mode || qaMode) === 'none') return 'skipped';
      if (status === 'complete' || idx < currentStepIdx) return qa?.status || 'unverified';
    }
    if (stage.id === 'gemma' && status === 'complete') return 'unverified';
    if (status === 'complete') return 'completed';
    if (status === 'error' && isThisStep) return 'error';
    if (status === 'cancelled' && isThisStep) return 'cancelled';
    if (idx < currentStepIdx) return 'completed';
    if (idx === currentStepIdx && (status === 'processing' || status === 'uploading')) {
      return 'active';
    }
    return 'waiting';
  };

  const selectedStage = useMemo(
    () => stages.find((s) => s.id === selectedStageId) || null,
    [selectedStageId, stages]
  );

  const formatDuration = (sec) => {
    if (sec == null) return '—';
    const s = Math.max(0, Math.round(sec));
    return `${Math.floor(s / 60)}m ${s % 60}s`;
  };

  const lastEventTime = events.length ? new Date(events[events.length - 1].time) : null;
  const secondsSinceUpdate = lastEventTime
    ? Math.max(0, Math.round((now - lastEventTime.getTime()) / 1000))
    : null;

  const gemmaCompleted = qaWindows.filter((e) => e.data?.phase === 'completed');
  const gemmaTotal = qaWindows.length
    ? (qaWindows[qaWindows.length - 1].data?.total_windows || gemmaCompleted.length)
    : 0;

  const stageEvents = useMemo(() => {
    if (!selectedStageId) return [];
    const stage = stages.find((s) => s.id === selectedStageId);
    return events.filter(
      (e) => e.type === selectedStageId || (stage?.aliases && stage.aliases.includes(e.type))
    );
  }, [events, selectedStageId, stages]);

  return (
    <div className="pipeline-visualizer">
      {/* Header Info Bar */}
      <div className="pipeline-header-bar">
        <div className="pipeline-title-group">
          <span className="pipeline-subhead">PIPELINE RUNNER</span>
          <h2 className="pipeline-target-name">{sourceName || 'Current Audio Stream'}</h2>
          {jobId && (
            <div className="job-id-tag">
              <span>RUN ID:</span> <code>{jobId}</code>
            </div>
          )}
        </div>

        <div className="pipeline-status-group">
          <div className={`status-pill ${status}`}>
            <span className="status-dot" />
            {status.toUpperCase()}
          </div>
          <div className="view-toggle">
            <button
              type="button"
              className={`view-btn ${viewMode === 'graph' ? 'active' : ''}`}
              onClick={() => setViewMode('graph')}
              title="Graph View"
            >
              🕸️ Graph
            </button>
            <button
              type="button"
              className={`view-btn ${viewMode === 'list' ? 'active' : ''}`}
              onClick={() => setViewMode('list')}
              title="List View"
            >
              📋 Stepper
            </button>
          </div>
        </div>
      </div>

      {status === 'complete' && (
        <div className="qa-completion" role="status">
          <strong>Chart generated.</strong>
          {modelStages.length > 0 && (
            <dl className="chart-model-summary" aria-label="Models used in this chart">
              {modelStages.map(([key, label]) => (
                <div key={key}>
                  <dt>{label}</dt>
                  <dd>{report.model_summary[key]}</dd>
                </div>
              ))}
            </dl>
          )}
          {qa ? (
            <>
              <p>QA: {qa.status.replaceAll('_', ' ')}. {qa.completed ? 'Review completion verified.' : 'No verified QA completion receipt.'}</p>
              {qa.vocal_octave_warning_count > 0 && (
                <p>Vocal octave review needed for {qa.vocal_octave_warning_count} {qa.vocal_octave_warning_count === 1 ? 'note' : 'notes'}.</p>
              )}
              <p>Local: {qa.local.replaceAll('_', ' ')}. {qa.frontier === 'pending_review' ? 'The frontier packet is ready. Frontier review is still pending.' : `Frontier: ${qa.frontier.replaceAll('_', ' ')}.`}</p>
              {qa.frontier === 'pending_review' && onDownloadFrontier && (
                <button type="button" onClick={onDownloadFrontier}>Download frontier review packet</button>
              )}
              {report?.rhythm_listening_available && onDownloadRhythmListening && (
                <button type="button" onClick={onDownloadRhythmListening}>Download rhythm listening packet</button>
              )}
              {report?.keyboard_listening_available && onDownloadKeyboardListening && (
                <button type="button" onClick={onDownloadKeyboardListening}>Download keyboard listening packet</button>
              )}
              {report?.vocal_octave_listening_available && onDownloadVocalOctaveListening && (
                <button type="button" onClick={onDownloadVocalOctaveListening}>Download vocal octave listening packet</button>
              )}
            </>
          ) : <p>QA completion has not been verified.</p>}
        </div>
      )}
      {/* Progress Bar */}
      <div className="pipeline-progress-bar-container">
        <div
          className={`pipeline-progress-bar ${status}`}
          style={{
            width:
              status === 'complete'
                ? '100%'
                : `${Math.min(100, Math.max(5, ((currentStepIdx + 1) / stages.length) * 100))}%`,
          }}
        />
      </div>

      {/* Heartbeat / ETA strip */}
      {(status === 'processing' || status === 'uploading') && (
        <div className="heartbeat-strip">
          <span>💓 {heartbeat ? `stage=${heartbeat.stage}` : 'waiting for first heartbeat…'}</span>
          {heartbeat && <span> · elapsed {formatDuration(heartbeat.elapsed_sec)}</span>}
          {heartbeat?.eta_sec != null && <span> · ETA ~{formatDuration(heartbeat.eta_sec)}</span>}
          {secondsSinceUpdate != null && <span> · updated {secondsSinceUpdate}s ago</span>}
          {gemmaTotal > 0 && (
            <span> · Gemma {gemmaCompleted.length}/{gemmaTotal} windows</span>
          )}
        </div>
      )}

      {/* Main Flow Representation */}
      {viewMode === 'graph' ? (
        <div className="stage-graph-container">
          <div className="stage-graph-flow">
            {/* Group 1: Ingestion & Extraction */}
            <div className="graph-column">
              <div className="column-label">INGESTION</div>
              <div className="column-nodes">
                {stages.slice(0, 2).map((stage, i) => {
                  const state = getStageState(stage, i);
                  const isSelected = selectedStageId === stage.id;
                  return (
                    <button
                      type="button"
                      key={stage.id}
                      className={`stage-node ${state} ${isSelected ? 'selected' : ''}`}
                      onClick={() => onSelectStage(isSelected ? null : stage.id)}
                    >
                      <div className="node-icon">{stage.icon}</div>
                      <div className="node-info">
                        <div className="node-title">{stage.title}</div>
                        <div className="node-badge">{state.toUpperCase()}</div>
                      </div>
                    </button>
                  );
                })}
              </div>
            </div>

            <div className="flow-arrow">➔</div>

            {/* Group 2: Stem Separation */}
            <div className="graph-column">
              <div className="column-label">SEPARATION</div>
              <div className="column-nodes">
                {stages.slice(2, 3).map((stage, i) => {
                  const state = getStageState(stage, i + 2);
                  const isSelected = selectedStageId === stage.id;
                  return (
                    <button
                      type="button"
                      key={stage.id}
                      className={`stage-node ${state} ${isSelected ? 'selected' : ''}`}
                      onClick={() => onSelectStage(isSelected ? null : stage.id)}
                    >
                      <div className="node-icon">{stage.icon}</div>
                      <div className="node-info">
                        <div className="node-title">{stage.title}</div>
                        <div className="node-badge">{state.toUpperCase()}</div>
                      </div>
                    </button>
                  );
                })}
              </div>
            </div>

            <div className="flow-arrow">➔</div>

            {/* Group 3: Parallel ML Inference */}
            <div className="graph-column parallel">
              <div className="column-label">{workflow === 'specialist' ? 'TRANSCRIPTION & REFINEMENT' : 'ML INFERENCE'}</div>
              <div className="column-nodes parallel-grid">
                {stages.slice(3, 6).map((stage, i) => {
                  const state = getStageState(stage, i + 3);
                  const isSelected = selectedStageId === stage.id;
                  return (
                    <button
                      type="button"
                      key={stage.id}
                      className={`stage-node ${state} ${isSelected ? 'selected' : ''}`}
                      onClick={() => onSelectStage(isSelected ? null : stage.id)}
                    >
                      <div className="node-icon">{stage.icon}</div>
                      <div className="node-info">
                        <div className="node-title">{stage.title}</div>
                        <div className="node-badge">{state.toUpperCase()}</div>
                      </div>
                    </button>
                  );
                })}
              </div>
            </div>

            <div className="flow-arrow">➔</div>

            {/* Group 4: Gemma 4 VLM Multimodal QA */}
            <div className="graph-column gemma-column">
              <div className="column-label">VLM REFINEMENT</div>
              <div className="column-nodes">
                {stages.slice(6, 7).map((stage, i) => {
                  const state = getStageState(stage, i + 6);
                  const isSelected = selectedStageId === stage.id;
                  return (
                    <button
                      type="button"
                      key={stage.id}
                      className={`stage-node ${state} ${isSelected ? 'selected' : ''} gemma-node`}
                      onClick={() => onSelectStage(isSelected ? null : stage.id)}
                    >
                      <div className="node-icon">{stage.icon}</div>
                      <div className="node-info">
                        <div className="node-title">{stage.title}</div>
                        <div className="node-badge">{state.toUpperCase()}</div>
                      </div>
                    </button>
                  );
                })}
              </div>
            </div>

            <div className="flow-arrow">➔</div>

            {/* Group 5: Assembly & Delivery */}
            <div className="graph-column">
              <div className="column-label">ASSEMBLY</div>
              <div className="column-nodes">
                {stages.slice(7).map((stage, i) => {
                  const state = getStageState(stage, i + 7);
                  const isSelected = selectedStageId === stage.id;
                  return (
                    <button
                      type="button"
                      key={stage.id}
                      className={`stage-node ${state} ${isSelected ? 'selected' : ''}`}
                      onClick={() => onSelectStage(isSelected ? null : stage.id)}
                    >
                      <div className="node-icon">{stage.icon}</div>
                      <div className="node-info">
                        <div className="node-title">{stage.title}</div>
                        <div className="node-badge">{state.toUpperCase()}</div>
                      </div>
                    </button>
                  );
                })}
              </div>
            </div>
          </div>
        </div>
      ) : (
        /* Stepper List View */
        <div className="stage-list-view">
          {stages.map((stage, idx) => {
            const state = getStageState(stage, idx);
            const isSelected = selectedStageId === stage.id;
            const relevantEvents = events.filter(
              (e) => e.type === stage.id || (stage.aliases && stage.aliases.includes(e.type))
            );
            const lastEvent = relevantEvents[relevantEvents.length - 1];

            return (
              <div
                key={stage.id}
                className={`stepper-item ${state} ${isSelected ? 'selected' : ''}`}
                onClick={() => onSelectStage(isSelected ? null : stage.id)}
                role="button"
                tabIndex={0}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' || e.key === ' ') {
                    onSelectStage(isSelected ? null : stage.id);
                  }
                }}
              >
                <div className="stepper-icon-wrap">
                  <span className="stepper-icon">{stage.icon}</span>
                </div>
                <div className="stepper-main">
                  <div className="stepper-title-row">
                    <span className="stepper-title">{stage.title}</span>
                    <span className="stepper-badge">{state.toUpperCase()}</span>
                  </div>
                  <div className="stepper-desc">{stage.description}</div>
                  {lastEvent && lastEvent.data && (
                    <div className="stepper-event-snippet">
                      {lastEvent.data.output && `Output: ${lastEvent.data.output}`}
                      {lastEvent.data.md5 && `MD5: ${lastEvent.data.md5}`}
                      {lastEvent.data.file && `Target: ${lastEvent.data.file}`}
                    </div>
                  )}
                </div>
                <div className="stepper-expand-arrow">{isSelected ? '▼' : '▶'}</div>
              </div>
            );
          })}
        </div>
      )}

      {/* Expandable Per-Stage Detail Drawer */}
      {selectedStage && (
        <div className="stage-detail-drawer">
          <div className="drawer-header">
            <div className="drawer-title">
              <span className="drawer-icon">{selectedStage.icon}</span>
              <div>
                <h3>{selectedStage.title}</h3>
                <span className="drawer-category">{selectedStage.category} Stage</span>
              </div>
            </div>
            <button
              type="button"
              className="btn-close-drawer"
              onClick={() => onSelectStage(null)}
              aria-label="Close stage details"
            >
              ✕
            </button>
          </div>

          <div className="drawer-body">
            <p className="drawer-desc">{selectedStage.description}</p>

            <div className="drawer-section">
              <h4>Stage Events &amp; Payload Data:</h4>
              {stageEvents.length > 0 ? (
                <div className="drawer-events-list">
                  {stageEvents.map((ev, i) => (
                    <div key={i} className="drawer-event-item">
                      <div className="drawer-event-time">
                        {ev.time ? new Date(ev.time).toLocaleTimeString() : 'Now'}
                      </div>
                      <pre className="drawer-event-json">
                        {JSON.stringify(ev.data, null, 2)}
                      </pre>
                    </div>
                  ))}
                </div>
              ) : (
                <div className="drawer-empty-state">
                  No specific events captured for this stage yet.
                </div>
              )}
            </div>
          </div>
        </div>
      )}

      {status === 'disconnected' && (
        <div role="alert" className="qa-completion">
          <strong>Progress disconnected</strong>
          <p>{errorMessage}</p>
          <p>The job may still be running. Reconnect to check its status without restarting it.</p>
          <button type="button" className="btn-secondary" onClick={onReconnect}>Reconnect to job</button>
        </div>
      )}

      {/* Error Banner */}
      {status === 'error' && errorMessage && (
        <div className="pipeline-error-card">
          <div className="error-icon">⚠️</div>
          <div className="error-details">
            <div className="error-title">Pipeline Execution Failed</div>
            <div className="error-message">{errorMessage}</div>
          </div>
        </div>
      )}

      {/* Gemma QA inspection */}
      {(qaWindows.length > 0 || qaImages.length > 0) && (
        <div className="gemma-inspection">
          <h4>{workflow === 'specialist' ? 'Review sheets — prepared materials, not completed review' : `QA Windows (${gemmaCompleted.length}/${gemmaTotal || qaWindows.length})`}</h4>
          <div className="gemma-windows">
            {gemmaCompleted.slice(-12).map((ev, i) => (
              <div key={i} className="gemma-window-chip">
                <span>
                  {ev.data.window_start}s–{ev.data.window_end}s
                </span>
                <span> · {ev.data.corrected_notes}/{ev.data.local_notes} notes</span>
                <span> · conf {typeof ev.data.confidence === 'number' && Number.isFinite(ev.data.confidence) ? ev.data.confidence.toFixed(2) : 'unavailable'}</span>
              </div>
            ))}
          </div>
          {qaImages.length > 0 && (
            <div className="qa-gallery">
              {qaImages.map((name) => (
                <ReviewImage
                  key={name}
                  url={`${apiBase}/api/jobs/${jobId}/qa-images/${name}`}
                  name={name}
                />
              ))}
            </div>
          )}
        </div>
      )}

      {/* FeedPak report */}
      {report && (
        <div className="feedpak-report">
          <h4>📦 FeedPak Report</h4>
          <div className="report-grid">
            <span>Notes: <strong>{report.note_count}</strong></span>
            <span>Duration: <strong>{report.duration_sec}s</strong></span>
            <span>Density: <strong>{report.notes_per_second}/s</strong></span>
            <span>Size: <strong>{(report.artifact_bytes / 1024 / 1024).toFixed(1)} MB</strong></span>
          </div>
          {report.strings && (
            <div className="report-strings">
              Strings: {Object.entries(report.strings).map(([s, c]) => (
                <span key={s} className="string-chip">S{s}: {c}</span>
              ))}
            </div>
          )}
        </div>
      )}

      {/* Stage checkpoints + replay */}
      {((checkpoints && checkpoints.length > 0) || replayable || (report?.checkpoints?.length > 0)) && (
        <div className="checkpoint-strip">
          <span className="checkpoint-label">💾 Checkpoints:</span>
          <span className="checkpoint-stages">
            {(checkpoints.length > 0 ? checkpoints : (report?.checkpoints || [])).join(' → ')}
          </span>
          {replayable && onReplay && (status === 'error' || status === 'complete') && (
            <button type="button" className="btn-secondary" onClick={onReplay}>
              ↻ Replay from QA
            </button>
          )}
        </div>
      )}

      {status === 'complete' && report?.additional_formats?.includes('gp5') && (
        <ConversionReport format="GP5" report={report.gp5_interchange} />
      )}
      {status === 'complete' && report?.additional_formats?.includes('musicxml') && (
        <ConversionReport format="MusicXML" report={report.musicxml_interchange} />
      )}

      {/* Actions Toolbar */}
      <div className="pipeline-actions-bar">
        {status === 'complete' && (
          <><button type="button" className="btn-primary pulse-btn" onClick={() => onDownload()}>
            📦 Download FeedPak
          </button>
          {report?.additional_formats?.map((format) => (
            <button type="button" key={format} onClick={() => onDownload(format)}>
              Download {format === 'gp5' ? 'Guitar Pro 5' : 'MusicXML'}
            </button>
          ))}</>
        )}

        {(status === 'processing' || status === 'uploading' || status === 'disconnected') && (
          <button type="button" className="btn-cancel" onClick={onCancel}>
            🛑 Cancel Job
          </button>
        )}

        <button type="button" className="btn-secondary" onClick={onReset}>
          🔄 Process Another File
        </button>
      </div>
    </div>
  );
}

export default PipelineVisualizer;
