import { submitSpecialist, recoverSubmission, savedSubmission, forgetSubmission } from './utils/submission';
import { lazy, Suspense, useState, useEffect, useCallback, useRef } from 'react';
import './index.css';
import './App.css';
import { FileDropzone } from './components/FileDropzone';
import { PipelineVisualizer } from './components/PipelineVisualizer';
import { LogConsole } from './components/LogConsole';
import { streamJobProgress, terminalEventForStatus } from './utils/sse';


const ChartStudio = lazy(() => import('./ChartStudio'));

const API_BASE = (import.meta.env.VITE_API_BASE || '').replace(/\/$/, '');

const authHeaders = () => {
  const token = window.localStorage.getItem('feedbackApiToken');
  return token ? { Authorization: `Bearer ${token}` } : {};
};

function App() {
  const [studioOpened, setStudioOpened] = useState(false);
  const submission = useRef(null);
  const [currentView, setCurrentView] = useState('inference'); // 'inference' or 'training'
  const [file, setFile] = useState(null);
  const [qaMode, setQaMode] = useState('');
  const [melodyMode, setMelodyMode] = useState('adaptive');
  const [compactGrips, setCompactGrips] = useState(false);
  const [pipelineOptions, setPipelineOptions] = useState({ preset: 'default' });
  const [pipelineCapabilities, setPipelineCapabilities] = useState(null);
  const [workflow, setWorkflow] = useState('specialist');
  const [jobIdInput, setJobIdInput] = useState('');
  const [jobId, setJobId] = useState('');
  const progressCursor = useRef({ jobId: '', id: '' });
  const [status, setStatus] = useState('idle'); // 'idle', 'uploading', 'processing', 'complete', 'error', 'cancelled'
  const [currentStep, setCurrentStep] = useState('');
  const [errorMessage, setErrorMessage] = useState('');
  const [events, setEvents] = useState([]);
  const [logs, setLogs] = useState([]);
  const [selectedStageId, setSelectedStageId] = useState(null);
  const [jobHistory, setJobHistory] = useState([]);
  const [report, setReport] = useState(null);
  const [qaImages, setQaImages] = useState([]);
  const [checkpoints, setCheckpoints] = useState([]);
  const [replayable, setReplayable] = useState(false);
  const [apiToken, setApiToken] = useState(
    () => window.localStorage.getItem('feedbackApiToken') || ''
  );

  useEffect(() => {
    const controller = new AbortController();
    fetch(`${API_BASE}/api/pipeline/capabilities`, {
      headers: authHeaders(),
      signal: controller.signal,
    }).then(async (response) => {
      if (!controller.signal.aborted) {
        const capabilities = response.ok ? await response.json() : null;
        if (!controller.signal.aborted) setPipelineCapabilities(capabilities);
      }
    }).catch(() => {
      if (!controller.signal.aborted) setPipelineCapabilities(null);
    });
    return () => controller.abort();
  }, [apiToken]);

  const fetchJobLogs = useCallback(async (targetJobId) => {
    if (!targetJobId) return;
    try {
      const res = await fetch(`${API_BASE}/api/jobs/${targetJobId}/logs`, {
        headers: authHeaders(),
      });
      if (res.ok) {
        const data = await res.json();
        if (data.logs && Array.isArray(data.logs)) {
          setLogs(data.logs);
        }
      }
    } catch (err) {
      console.warn('Could not fetch logs for job:', err);
    }
  }, []);

  // Poll for logs periodically during processing
  useEffect(() => {
    if (!jobId || (status !== 'processing' && status !== 'uploading')) return;

    const timer = setTimeout(() => {
      fetchJobLogs(jobId);
    }, 0);

    const interval = setInterval(() => {
      fetchJobLogs(jobId);
    }, 2500);

    return () => {
      clearTimeout(timer);
      clearInterval(interval);
    };
  }, [jobId, status, fetchJobLogs]);

  const fetchJobHistory = useCallback(async () => {
    try {
      const res = await fetch(`${API_BASE}/api/jobs`, { headers: authHeaders() });
      if (res.ok) {
        const data = await res.json();
        setJobHistory(Array.isArray(data) ? data : []);
      }
    } catch (err) {
      console.warn('Could not fetch job history:', err);
    }
  }, []);

  const fetchReport = useCallback(async (targetJobId) => {
    if (!targetJobId) return;
    try {
      const res = await fetch(`${API_BASE}/api/jobs/${targetJobId}/report`, {
        headers: authHeaders(),
      });
      if (res.ok) setReport(await res.json());
      else setReport(null);
    } catch {
      setReport(null);
    }
  }, []);

  const fetchQaImages = useCallback(async (targetJobId) => {
    if (!targetJobId) return;
    try {
      const res = await fetch(`${API_BASE}/api/jobs/${targetJobId}/qa-images`, {
        headers: authHeaders(),
      });
      if (res.ok) {
        const data = await res.json();
        setQaImages(Array.isArray(data.images) ? data.images : []);
      }
    } catch {
      /* best effort */
    }
  }, []);

  const fetchCheckpoints = useCallback(async (targetJobId) => {
    if (!targetJobId) return;
    try {
      const res = await fetch(`${API_BASE}/api/jobs/${targetJobId}/checkpoints`, {
        headers: authHeaders(),
      });
      if (res.ok) {
        const data = await res.json();
        setCheckpoints(Array.isArray(data.completed) ? data.completed : []);
        setReplayable(Boolean(data.replayable_from_qa));
      }
    } catch {
      /* best effort */
    }
  }, []);

  useEffect(() => {
    const timer = setTimeout(fetchJobHistory, 0);
    const interval = setInterval(fetchJobHistory, 10000);
    return () => {
      clearTimeout(timer);
      clearInterval(interval);
    };
  }, [fetchJobHistory]);

  useEffect(() => {
    if (!jobId) return;
    if (status === 'processing' || status === 'uploading') {
      const timer = setTimeout(() => {
        fetchQaImages(jobId);
        fetchCheckpoints(jobId);
      }, 0);
      const interval = setInterval(() => {
        fetchQaImages(jobId);
        fetchCheckpoints(jobId);
      }, 10000);
      return () => {
        clearTimeout(timer);
        clearInterval(interval);
      };
    }
    if (status === 'complete') {
      const timer = setTimeout(() => {
        fetchReport(jobId);
        fetchJobHistory();
        fetchQaImages(jobId);
        fetchCheckpoints(jobId);
      }, 0);
      return () => clearTimeout(timer);
    }
  }, [jobId, status, fetchReport, fetchQaImages, fetchCheckpoints, fetchJobHistory]);

  // Handle SSE Progress Stream
  useEffect(() => {
    const controller = new AbortController();

    if ((status === 'processing' || status === 'uploading') && jobId) {
      if (progressCursor.current.jobId !== jobId) progressCursor.current = { jobId, id: '' };
      const cursor = progressCursor.current;
      const handleSseEvent = (eventType, rawData) => {
        try {
          const parsed = JSON.parse(rawData);
          if (parsed.workflow) setWorkflow(parsed.workflow);
          if (eventType === 'snapshot') eventType = terminalEventForStatus(parsed.status) || parsed.stage || 'snapshot';

          let mappedStep = eventType;
          if (eventType === 'audio_start') {
            mappedStep = 'extraction';
          }
          if (
            ['pipeline_complete', 'audio_complete', 'replay_complete'].includes(
              eventType
            )
          ) {
            mappedStep = 'pipeline_complete';
          }

          setEvents((prev) => [...prev, { type: mappedStep, data: parsed, time: new Date() }]);
          setCurrentStep(mappedStep);

          if (
            ['pipeline_complete', 'audio_complete', 'replay_complete'].includes(
              eventType
            )
          ) {
            setStatus('complete');
            fetchJobLogs(jobId);
            return true;
          } else if (
            ['pipeline_error', 'audio_error'].includes(eventType)
          ) {
            setStatus('error');
            setErrorMessage(parsed.error || 'Pipeline execution failed');
            fetchJobLogs(jobId);
            return true;
          } else if (eventType === 'pipeline_cancelled') {
            setStatus('cancelled');
            fetchJobLogs(jobId);
            return true;
          }
        } catch (err) {
          console.error('Failed to parse SSE event:', err);
        }
      };

      streamJobProgress({
        url: `${API_BASE}/api/jobs/${jobId}/progress`,
        snapshotUrl: `${API_BASE}/api/jobs/${jobId}`,
        headers: authHeaders(),
        signal: controller.signal,
        lastEventId: cursor.id,
        onId: (id) => { cursor.id = id; },
        onEvent: ({ event, data }) => handleSseEvent(event, data),
        onSnapshot: (snapshot) => {
          const terminalEvent = terminalEventForStatus(snapshot.status);
          if (terminalEvent) return handleSseEvent(terminalEvent, JSON.stringify(snapshot));
          return false;
        },
      }).catch((error) => {
        if (error.name !== 'AbortError') {
          setStatus('error');
          setErrorMessage(error.message);
        }
      });
    }

    return () => controller.abort();
  }, [jobId, status, fetchJobLogs]);

  useEffect(() => {
    const id = savedSubmission(API_BASE);
    if (!id) return;
    const controller = new AbortController();
    controller.submissionId = id;
    submission.current = controller;
    recoverSubmission(API_BASE, authHeaders(), id, controller.signal).then(job => {
      if (controller.signal.aborted) return;
      setJobId(job.job_id);
      setWorkflow(job.workflow || 'specialist');
      setStatus(({ COMPLETED: 'complete', FAILED: 'error', CANCELLED: 'cancelled' })[job.status] || 'processing');
      if (job.stage) setCurrentStep(job.stage);
      if (job.error) setErrorMessage(job.error);
    }).catch(error => {
      if (!controller.signal.aborted) {
        setStatus('error');
        setErrorMessage(error.message);
      }
    });
    return () => controller.abort();
  }, []);

  useEffect(() => {
    if (['complete', 'cancelled'].includes(status)) forgetSubmission(API_BASE, submission.current?.submissionId);
  }, [status]);

  const resetState = () => {
    forgetSubmission(API_BASE, submission.current?.submissionId);
    submission.current?.abort();
    submission.current = null;
    setFile(null);
    setJobId('');
    setJobIdInput('');
    setStatus('idle');
    setCurrentStep('');
    setErrorMessage('');
    setEvents([]);
    setLogs([]);
    setSelectedStageId(null);
    setReport(null);
    setQaImages([]);
    setCheckpoints([]);
    setReplayable(false);
    fetchJobHistory();
  };

  const downloadReviewFile = async (route, filename) => {
    try {
      const res = await fetch(`${API_BASE}/api/jobs/${jobId}/${route}`, { headers: authHeaders() });
      if (!res.ok) throw new Error(`Review packet unavailable (${res.status})`);
      const url = URL.createObjectURL(await res.blob());
      const link = document.createElement('a');
      link.href = url;
      link.download = filename;
      link.click();
      URL.revokeObjectURL(url);
    } catch (error) {
      setErrorMessage(error.message);
    }
  };

  const startProcessing = async () => {
    if (!file || !qaMode) return;
    setWorkflow('specialist');

    setStatus('uploading');
    setEvents([
      {
        type: 'upload',
        data: { message: `Uploading ${file.name} to local API server...` },
        time: new Date(),
      },
    ]);
    setCurrentStep('upload');

    submission.current?.abort();
    const controller = new AbortController();
    submission.current = controller;
    const formData = new FormData();
    formData.append('file', file);
    formData.append('qa_mode', qaMode);
    formData.append('melody_mode', melodyMode);
    formData.append('compact_grips', String(compactGrips));
    for (const [option, value] of Object.entries(pipelineOptions)) {
      if (value) formData.append(option, value);
    }

    try {
      const payload = await submitSpecialist(API_BASE,authHeaders(),formData,controller);
      if (controller.signal.aborted) return;
      setJobId(payload.job_id);
      setStatus('processing');
    } catch (err) {
      if (controller.signal.aborted) return;
      console.error(err);
      setStatus('error');
      setErrorMessage(err.message);
    }
  };

  const loadPastJob = async (targetJobId) => {
    const normalizedId = String(targetJobId || '').trim().replace(/-/g, '').toLowerCase();
    if (!normalizedId) return;
    if (!/^[0-9a-f]{32}$/.test(normalizedId)) {
      setJobId('');
      setStatus('error');
      setErrorMessage('Invalid job ID. Enter a 32-character hex job ID.');
      return;
    }
    setErrorMessage('');
    setStatus('processing');
    setJobId(normalizedId);
    setEvents([
      {
        type: 'upload',
        data: { message: `Loading run state for Job ID: ${normalizedId}` },
        time: new Date(),
      },
    ]);

    try {
      // 1. Fetch job state
      const res = await fetch(`${API_BASE}/api/jobs/${normalizedId}`, {
        headers: authHeaders(),
      });
      if (!res.ok) {
        throw new Error(`Job not found or unauthorized (Status: ${res.status})`);
      }
      const data = await res.json();

      let mappedStatus = 'processing';
      if (data.status === 'COMPLETED') mappedStatus = 'complete';
      else if (data.status === 'FAILED') mappedStatus = 'error';
      else if (data.status === 'CANCELLED') mappedStatus = 'cancelled';

      setWorkflow(data.workflow || 'legacy');
      setStatus(mappedStatus);
      if (data.stage) setCurrentStep(data.stage);
      if (data.error) setErrorMessage(data.error);

      // 2. Fetch logs & events
      await fetchJobLogs(normalizedId);
      fetchReport(normalizedId);
      fetchQaImages(normalizedId);
      fetchCheckpoints(normalizedId);
    } catch (err) {
      setJobId('');
      setStatus('error');
      setErrorMessage(err.message);
    }
  };

  const replayJob = async (targetJobId) => {
    const source = targetJobId || jobId;
    if (!source) return;
    try {
      const response = await fetch(`${API_BASE}/api/jobs/${source}/replay`, {
        method: 'POST',
        headers: authHeaders(),
      });
      if (!response.ok) {
        const detail = await response.text();
        throw new Error(`Replay failed (${response.status}): ${detail}`);
      }
      const payload = await response.json();
      setJobId(payload.job_id);
      setStatus('processing');
      setCurrentStep('replay_start');
      setErrorMessage('');
      setEvents([
        {
          type: 'replay_start',
          data: { message: `Replaying ${source} from QA checkpoint…` },
          time: new Date(),
        },
      ]);
      setReport(null);
      setQaImages([]);
      setCheckpoints([]);
      setReplayable(false);
    } catch (err) {
      setErrorMessage(err.message);
    }
  };

  const cancelProcessing = async () => {
    if (!jobId) { resetState(); return; }
    try {
      const response = await fetch(`${API_BASE}/api/jobs/${jobId}/cancel`, {
        method: 'POST',
        headers: authHeaders(),
      });
      if (!response.ok) throw new Error(`Cancellation failed: ${response.status}`);
      const result = await response.json();
      setStatus(({ COMPLETED: 'complete', FAILED: 'error', CANCELLED: 'cancelled' })[result.status] || 'processing');
      setCurrentStep('');
    } catch (err) {
      setErrorMessage(err.message);
    }
  };

  const downloadArtifact = async (format = 'feedpak') => {
    if (!jobId) return;
    try {
      const query = format === 'feedpak' ? '' : `?file_format=${encodeURIComponent(format)}`;
      const response = await fetch(`${API_BASE}/api/jobs/${jobId}/artifact${query}`, {
        headers: authHeaders(),
      });
      if (!response.ok) throw new Error(`Artifact download failed: ${response.status}`);
      const blobUrl = URL.createObjectURL(await response.blob());
      const link = document.createElement('a');
      link.href = blobUrl;
      link.download = `${jobId}.${format}`;
      link.click();
      URL.revokeObjectURL(blobUrl);
    } catch (err) {
      setErrorMessage(err.message);
    }
  };

  const isPipelineActive = status !== 'idle' && (status !== 'error' || Boolean(jobId));

  const heartbeatInfo = (() => {
    const beats = events.filter((e) => e.type === 'heartbeat');
    if (!beats.length) return null;
    const last = beats[beats.length - 1];
    return {
      count: beats.length,
      time: last.time,
      ...last.data,
    };
  })();

  const qaWindows = events.filter((e) => e.type === 'qa_window' || e.type === 'gemma');

  return (
    <div className="app-container">
      {/* Navigation & Header */}
      <header className="app-header">
        <div className="app-header-left">
          <div className="logo-badge">⚡ FEEDBACK</div>
          <h1 className="app-title">FeedBack Chart Studio</h1>
        </div>

        <div className="app-header-right">
          <div className="token-input-wrap">
            <span className="token-icon">🔑</span>
            <input
              aria-label="API token"
              type="password"
              placeholder="API Token"
              value={apiToken}
              className="token-input"
              onChange={(event) => {
                const token = event.target.value;
                setApiToken(token);
                window.localStorage.setItem('feedbackApiToken', token);
              }}
            />
          </div>

          <div className="view-switch-tabs">
            <button
              type="button"
              className={`btn-tab ${currentView === 'inference' ? 'active' : ''}`}
              onClick={() => setCurrentView('inference')}
            >
              🎸 Inference Pipeline
            </button>
            <button
              type="button"
              className={`btn-tab ${currentView === 'studio' ? 'active' : ''}`}
              onClick={() => { setStudioOpened(true); setCurrentView('studio'); }}
            >
              🎛️ Chart Studio
            </button>
          </div>
        </div>
      </header>

      {/* Main View Area */}
      {currentView === 'inference' ? (
        <main className="main-content">
          {!jobId && errorMessage && <div role="alert">{errorMessage}</div>}
          {!isPipelineActive ? (
            <FileDropzone
              file={file}
              qaMode={qaMode}
              onQaModeChange={setQaMode}
              melodyMode={melodyMode}
              onMelodyModeChange={setMelodyMode}
              compactGrips={compactGrips}
              onCompactGripsChange={setCompactGrips}
              pipelineOptions={pipelineOptions}
              pipelineCapabilities={pipelineCapabilities}
              onPipelineOptionsChange={setPipelineOptions}
              onFileSelect={(f) => {
                setFile(f);
              }}
              onFileClear={() => setFile(null)}
              jobIdInput={jobIdInput}
              onJobIdInputChange={setJobIdInput}
              onLoadJob={loadPastJob}
              onStartPipeline={() => {
                if (file) startProcessing();
              }}
              isUploading={status === 'uploading'}
              disabled={status === 'processing'}
              jobHistory={jobHistory}
              onRefreshHistory={fetchJobHistory}
              onReplay={replayJob}
            />
          ) : (
            <PipelineVisualizer
              status={status}
              currentStep={currentStep}
              events={events}
              errorMessage={errorMessage}
              jobId={jobId}
              sourceName={file?.name || `Job: ${jobId}`}
              onCancel={cancelProcessing}
              onDownload={downloadArtifact}
              onReset={resetState}
              onReplay={() => replayJob(jobId)}
              selectedStageId={selectedStageId}
              onSelectStage={setSelectedStageId}
              heartbeat={heartbeatInfo}
              qaWindows={qaWindows}
              qaImages={qaImages}
              report={report}
              workflow={workflow}
              qaMode={qaMode}
              onDownloadFrontier={() => downloadReviewFile('frontier-packet', 'frontier_qa_packet.json')}
              onDownloadRhythmListening={() => downloadReviewFile('rhythm-listening', 'rhythm_listening.zip')}
              onDownloadKeyboardListening={() => downloadReviewFile('keyboard-listening', 'keyboard_listening.zip')}
              onDownloadVocalOctaveListening={() => downloadReviewFile('vocal-octave-listening', 'vocal_octave_listening.zip')}
              checkpoints={checkpoints}
              replayable={replayable}
              apiBase={API_BASE}
            />
          )}

          {/* Expandable Live / Historical Log Console */}
          <LogConsole
            logs={logs}
            events={events}
            isLive={status === 'processing' || status === 'uploading'}
            onClear={() => {
              setLogs([]);
              setEvents([]);
            }}
          />
        </main>
      ) : null}
      {studioOpened && (
        <div hidden={currentView !== 'studio'} key={apiToken}>
          <Suspense fallback={<div className="glass-panel">Loading Interactive Chart Studio…</div>}>
            <ChartStudio apiBase={API_BASE} authHeaders={authHeaders} active={currentView === 'studio'} />
          </Suspense>
        </div>
      )}
    </div>
  );
}

export default App;
