import { useState, useRef } from 'react';

const ALLOWED_EXTENSIONS = ['.mp3', '.wav', '.flac', '.ogg', '.m4a'];

const BUILTIN_PRESETS = [
  { id: 'default', description: 'Default (Studio Quality)' },
  { id: 'fast', description: 'Fast Draft' },
  { id: 'low_vram', description: 'Demucs Draft' },
  { id: 'full_band', description: 'Full Band', exporters: ['feedpak', 'musicxml', 'gp5'] },
];

const FALLBACK_STAGES = {
  separator: [
    { id: 'roformer', description: 'BS-Roformer' },
    { id: 'demucs', description: 'Demucs (6 stems)' },
    { id: 'stem_fission', description: 'Stem Fission Large + BS-Roformer' },
    { id: 'none', description: 'Off' },
  ],
  pitch_transcriber: [
    { id: 'tart', description: 'TART Stage-1' },
    { id: 'muscriptor_lora', description: 'MuScriptor LoRA' },
  ],
  corroborator: [
    { id: 'auto', description: 'Automatic' },
    { id: 'muscriptor', description: 'MuScriptor' },
    { id: 'yourmt3', description: 'YourMT3+' },
    { id: 'off', description: 'Off' },
  ],
  exporter: [
    { id: 'musicxml', description: 'MusicXML' },
    { id: 'gp5', description: 'Guitar Pro 5' },
  ],
};

const SEPARATOR_ALIASES = { bs_roformer: 'roformer', htdemucs_6s: 'demucs' };

function modelOptions(models, aliases = {}) {
  return models.map(({ id, description, available }) => (
    <option key={id} value={aliases[id] || id}>
      {description}{available === false ? ' (setup required)' : ''}
    </option>
  ));
}

function formatBytes(bytes) {
  if (bytes === 0 || !bytes) return '0 Bytes';
  const k = 1024;
  const sizes = ['Bytes', 'KB', 'MB', 'GB'];
  const i = Math.floor(Math.log(bytes) / Math.log(k));
  return parseFloat((bytes / Math.pow(k, i)).toFixed(2)) + ' ' + sizes[i];
}

export function FileDropzone({
  file,
  onFileSelect,
  onFileClear,
  jobIdInput,
  onJobIdInputChange,
  onLoadJob,
  onStartPipeline,
  qaMode = '',
  onQaModeChange,
  melodyMode = 'adaptive',
  onMelodyModeChange,
  compactGrips = false,
  onCompactGripsChange,
  pipelineOptions = {},
  pipelineCapabilities,
  onPipelineOptionsChange,
  isUploading,
  disabled,
  jobHistory = [],
  onRefreshHistory,
  onReplay,
}) {
  const [isDragging, setIsDragging] = useState(false);
  const [activeTab, setActiveTab] = useState('file'); // 'file', 'history'
  const fileInputRef = useRef(null);
  const { preset = 'default', separator = '', stage1_backend = '', corroborator = '' } = pipelineOptions;
  const updatePipelineOptions = (changes) => onPipelineOptionsChange?.({ ...pipelineOptions, ...changes });
  const presets = pipelineCapabilities?.presets || BUILTIN_PRESETS;
  const stages = pipelineCapabilities?.stages || FALLBACK_STAGES;
  const inheritedExporters = presets.find((item) => item.id === preset)?.exporters || ['feedpak', 'musicxml'];
  const selectedExporters = [...new Set(['feedpak', ...(pipelineOptions.exporters ? pipelineOptions.exporters.split(',') : inheritedExporters)].filter(Boolean))];
  const changeExporter = (name, enabled) => {
    const exporters = enabled ? [...selectedExporters, name] : selectedExporters.filter((id) => id !== name);
    updatePipelineOptions({ exporters: exporters.join(',') });
  };

  const handleDragOver = (e) => {
    e.preventDefault();
    if (disabled) return;
    setIsDragging(true);
  };

  const handleDragLeave = () => {
    setIsDragging(false);
  };

  const handleDrop = (e) => {
    e.preventDefault();
    setIsDragging(false);
    if (disabled) return;

    if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      const droppedFile = e.dataTransfer.files[0];
      const fname = droppedFile.name.toLowerCase();
      if (ALLOWED_EXTENSIONS.some((ext) => fname.endsWith(ext))) {
        onFileSelect(droppedFile);
      } else {
        alert('Please upload an audio file (.mp3, .wav, .flac, .ogg, .m4a)!');
      }
    }
  };

  const handleFileInputChange = (e) => {
    if (e.target.files && e.target.files.length > 0) {
      onFileSelect(e.target.files[0]);
    }
  };


  return (
    <div className="file-ingestion-card">
      <div className="qa-choice">
        <label htmlFor="compact-grips">Guitar fingering</label>
        <select id="compact-grips" value={String(compactGrips)} disabled={disabled} onChange={(e) => onCompactGripsChange?.(e.target.value === 'true')}>
          <option value="false">Standard fingering</option>
          <option value="true">Prefer compact grips</option>
        </select>
      </div>
      <div className="qa-choice">
        <label htmlFor="melody-mode">Melody to play</label>
        <select id="melody-mode" value={melodyMode} disabled={disabled} onChange={(e) => onMelodyModeChange?.(e.target.value)}>
          <option value="adaptive">Follow singing over repeating loops</option>
          <option value="instrument">Instrument only</option>
          <option value="vocal">Prefer sung melody</option>
        </select>
        <p>Follow whole sung phrases when the backing repeats, while keeping the loop-building intro and changing instrumental leads.</p>
        <label htmlFor="qa-mode">QA and arrangement review</label>
        <select id="qa-mode" value={qaMode} disabled={disabled} onChange={(e) => onQaModeChange?.(e.target.value)}>
          <option value="">Choose before charting…</option>
          <option value="both">Both — local QA + frontier review materials</option>
          <option value="local">Local AI only</option>
          <option value="frontier">Frontier review materials</option>
          <option value="none">Skip QA</option>
        </select>
        <p>Local QA needs a configured local server. Frontier review must be performed after generation; no API review runs automatically.</p>
        <p>Upload one song up to 10 minutes. Split longer recordings first.</p>
      </div>
      <div className="ingestion-tabs">
        <button
          type="button"
          className={`ingestion-tab ${activeTab === 'file' ? 'active' : ''}`}
          onClick={() => setActiveTab('file')}
        >
          📁 Upload File
        </button>
        <button
          type="button"
          className={`ingestion-tab ${activeTab === 'history' ? 'active' : ''}`}
          onClick={() => setActiveTab('history')}
        >
          🔍 Inspect Run ID
        </button>
      </div>

      {activeTab === 'file' && (
        <div className="tab-content">
          <details className="qa-choice pipeline-options">
            <summary>Pipeline Preset &amp; Models</summary>
            <div className="pipeline-model-grid">
              <label>
                Pipeline preset
                <select value={preset} disabled={disabled} onChange={(e) => updatePipelineOptions({ preset: e.target.value })}>
                  {modelOptions(presets)}
                </select>
              </label>
              <label>
                Stem separator
                <select value={separator} disabled={disabled} onChange={(e) => updatePipelineOptions({ separator: e.target.value })}>
                  <option value="">Preset default</option>
                  <option value="auto">Automatic</option>
                  {modelOptions(stages.separator, SEPARATOR_ALIASES)}
                </select>
              </label>
              <label>
                Pitch detector
                <select value={stage1_backend} disabled={disabled} onChange={(e) => {
                  const backend = e.target.value;
                  updatePipelineOptions({
                    stage1_backend: backend,
                    corroborator: backend === 'muscriptor_lora' && corroborator !== 'off' ? '' : corroborator,
                  });
                }}>
                  <option value="">Preset default</option>
                  {modelOptions(stages.pitch_transcriber)}
                </select>
              </label>
              <label>
                Corroborator
                <select value={corroborator} disabled={disabled} onChange={(e) => updatePipelineOptions({ corroborator: e.target.value })}>
                  <option value="">Preset default</option>
                  {modelOptions(stages.corroborator.filter(({ id }) => stage1_backend !== 'muscriptor_lora' || id === 'off'))}
                </select>
              </label>
            </div>
            {stage1_backend === 'muscriptor_lora' && <p>MuScriptor supplies the primary pitches on this route. Off skips secondary corroboration.</p>}
            <fieldset className="pipeline-exporters" disabled={disabled}>
              <legend>Additional exports</legend>
              {stages.exporter.filter(({ id }) => id !== 'feedpak').map(({ id, description, available }) => (
                <label key={id}>
                  <input type="checkbox" checked={selectedExporters.includes(id)} onChange={(e) => changeExporter(id, e.target.checked)} />
                  {description}{available === false ? ' (setup required)' : ''}
                </label>
              ))}
              {pipelineOptions.exporters && <button type="button" className="btn-secondary" onClick={() => updatePipelineOptions({ exporters: undefined })}>Use preset exports</button>}
            </fieldset>
          </details>
          {!file ? (
            <div
              className={`drop-zone ${isDragging ? 'active' : ''}`}
              onDragOver={handleDragOver}
              onDragLeave={handleDragLeave}
              onDrop={handleDrop}
              onClick={() => fileInputRef.current?.click()}
              role="button"
              tabIndex={0}
              aria-label="Drag and drop or browse for song file"
              onKeyDown={(e) => {
                if (e.key === 'Enter' || e.key === ' ') {
                  fileInputRef.current?.click();
                }
              }}
            >
              <div className="drop-zone-icon">🎸</div>
              <h3>Drag &amp; Drop Audio File</h3>
              <p>Supports .mp3, .wav, .flac, .ogg, .m4a</p>
              <div className="browse-badge">Browse Local Files</div>
              <input
                type="file"
                ref={fileInputRef}
                onChange={handleFileInputChange}
                accept=".mp3,.wav,.flac,.ogg,.m4a"
                style={{ display: 'none' }}
                aria-hidden="true"
              />
            </div>
          ) : (
            <div className="file-preview-card">
              <div className="file-preview-icon">🎵</div>
              <div className="file-preview-details">
                <div className="file-preview-title">{file.name}</div>
                <div className="file-preview-meta">
                  <span className="file-tag">Audio File</span>
                  <span className="file-size">{formatBytes(file.size)}</span>
                </div>
              </div>
              <button
                type="button"
                className="btn-clear"
                onClick={onFileClear}
                title="Remove file"
                aria-label="Remove selected file"
              >
                ✕
              </button>
            </div>
          )}

          <div className="action-row">
            <button
              type="button"
              className="btn-primary start-btn"
              disabled={!file || !qaMode || isUploading || disabled}
              onClick={onStartPipeline}
            >
              {isUploading ? (
                <>
                  <span className="spinner" /> Initializing...
                </>
              ) : (
                '🚀 Launch Pipeline'
              )}
            </button>
          </div>
        </div>
      )}

      {activeTab === 'history' && (
        <div className="tab-content">
          <div className="url-input-container">
            <label htmlFor="run-id-input" className="input-label">
              Load Prior Run or Job ID:
            </label>
            <div className="url-input-wrapper">
              <span className="url-icon">🆔</span>
              <input
                id="run-id-input"
                type="text"
                className="url-input"
                placeholder="e.g. 05f48f6160a44ae29235eeb7ebd5e22e"
                value={jobIdInput}
                onChange={(e) => onJobIdInputChange(e.target.value)}
              />
              {jobIdInput && (
                <button
                  type="button"
                  className="btn-clear-inline"
                  onClick={() => onJobIdInputChange('')}
                  aria-label="Clear Run ID"
                >
                  ✕
                </button>
              )}
            </div>
            <p className="helper-text">
              Enter any previous 32-character hex pipeline run ID (e.g.{' '}
              <code>05f48f6160a44ae29235eeb7ebd5e22e</code>; hyphens are stripped
              automatically) to inspect its execution state, stage progression,
              and expandable logs.
            </p>
          </div>

          <div className="action-row">
            <button
              type="button"
              className="btn-primary start-btn"
              disabled={!jobIdInput?.trim()}
              onClick={() => onLoadJob(jobIdInput.trim())}
            >
              🔍 Inspect Run State &amp; Logs
            </button>
            {onRefreshHistory && (
              <button type="button" className="btn-secondary" onClick={onRefreshHistory}>
                ↻ Refresh History
              </button>
            )}
          </div>

          <div className="history-list">
            <h4>Recent Runs ({jobHistory.length})</h4>
            {jobHistory.length === 0 ? (
              <p className="helper-text">No prior runs recorded yet.</p>
            ) : (
              <div className="history-items">
                {jobHistory.slice(0, 20).map((job) => (
                  <div key={job.job_id} className="history-row">
                    <button
                      type="button"
                      className="history-item"
                      onClick={() => onLoadJob(job.job_id)}
                      title={`Load ${job.job_id}`}
                    >
                      <span className={`history-status status-${(job.status || '').toLowerCase()}`}>
                        {job.status}
                      </span>
                      <span className="history-source">{job.source_name}</span>
                      <span className="history-stage">{job.stage}</span>
                      <code className="history-id">{job.job_id.slice(0, 8)}…</code>
                    </button>
                    {onReplay && job.workflow !== 'specialist' && (
                      <button
                        type="button"
                        className="btn-replay"
                        onClick={() => onReplay(job.job_id)}
                        title="Replay from QA checkpoint (skips download + GPU stages)"
                      >
                        ↻ QA
                      </button>
                    )}
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}

export default FileDropzone;
