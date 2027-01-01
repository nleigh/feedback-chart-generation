import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';
import { draftKey, saveDraft, openTabDraft } from './draftStore';
import { snapshotScope } from './snapshotStore';
import DraftSnapshots from './components/DraftSnapshots';
import InteractiveTabCanvas from './components/InteractiveTabCanvas';
import ConversionReport from './components/ConversionReport';
import PulseEditor from './components/PulseEditor';
import RepeatVoicing from './components/RepeatVoicing';
import { failureMessage, pushUndoSnapshot, stringLabel } from './utils/studioHelpers';

export default function ChartStudio({ apiBase, authHeaders, active = true }) {
  const drafts = useRef(new Map());
  const exportedRevisions = useRef(new WeakSet());
  const [revision, setRevision] = useState({ source: true });
  const [recoveryWarning, setRecoveryWarning] = useState('');
  const activeRevision = useRef(null);
  useLayoutEffect(() => {
    activeRevision.current = revision;
    return () => { activeRevision.current = null; };
  }, [revision]);
  const [charts, setCharts] = useState([]);
  const [selectedChartId, setSelectedChartId] = useState('');
  const [selectedArrangementId, setSelectedArrangementId] = useState('');
  const [ddLevel, setDdLevel] = useState(5);
  const [chart, setChart] = useState(null);
  const [pulseChoice, setPulseChoice] = useState(null);
  const beats = chart?.pulse?.choices?.[pulseChoice] ?? chart?.beats;
  const [notes, setNotes] = useState([]);
  const [anchors, setAnchors] = useState([]);
  const [undoStack, setUndoStack] = useState([]);
  const [redoStack, setRedoStack] = useState([]);

  const [selectedNoteIds, setSelectedNoteIds] = useState(() => new Set());
  const [region, setRegion] = useState(null);
  const [propagatedWindows, setPropagatedWindows] = useState([]);
  const [labelMode, setLabelMode] = useState('both');
  const [windowStart, setWindowStart] = useState(0);
  const [windowSpan, setWindowSpan] = useState(16);
  const [followPlayhead, setFollowPlayhead] = useState(true);

  const [activeStem, setActiveStem] = useState('guitar');
  const [stemAudioUrl, setStemAudioUrl] = useState('');
  const [currentTime, setCurrentTime] = useState(0);
  const [isPlaying, setIsPlaying] = useState(false);
  const [playbackRate, setPlaybackRate] = useState(1.0);
  const [loopRegion, setLoopRegion] = useState(false);

  const [anchorCenter, setAnchorCenter] = useState(10.5);
  const [similarityThreshold, setSimilarityThreshold] = useState(0.78);
  const [includeLoopArrangement, setIncludeLoopArrangement] = useState(false);
  const [syncFeedback, setSyncFeedback] = useState(true);
  const [outputStem, setOutputStem] = useState('');
  const [qaMode, setQaMode] = useState('both');
  const [qaPlan, setQaPlan] = useState(null);

  const [busy, setBusy] = useState(false);
  const [statusMsg, setStatusMsg] = useState('');
  const [errorMsg, setErrorMsg] = useState('');
  const [exportResult, setExportResult] = useState(null);

  const loadGeneration = useRef(0);
  const audioRef = useRef(null);
  const stemBlobUrlRef = useRef('');

  const fetchCharts = useCallback(async () => {
    setErrorMsg('');
    try {
      const res = await fetch(`${apiBase}/api/studio/charts`, {
        headers: authHeaders(),
      });
      if (!res.ok) throw new Error(`Failed to list studio charts (HTTP ${res.status})`);
      const data = await res.json();
      const items = Array.isArray(data.charts) ? data.charts : [];
      setCharts(items);
      if (!selectedChartId && items.length > 0) {
        setSelectedChartId(items[0].chart_id);
      }
    } catch (err) {
      setErrorMsg(err.message);
    }
  }, [apiBase, authHeaders, selectedChartId]);

  useEffect(() => {
    const timer = setTimeout(() => {
      fetchCharts();
    }, 0);
    return () => clearTimeout(timer);
  }, [fetchCharts]);

  useEffect(() => {
    if (!chart) return;
    const key = chart.recoveryKey ?? JSON.stringify([chart.chart_id, selectedArrangementId]);
    if (undoStack.length || redoStack.length) {
      const draft = { chart, notes, anchors, pulseChoice, locks: [], editHistory: [], revision, undoStack, redoStack };
      drafts.current.set(key, draft);
      const saved = exportedRevisions.current.has(revision);
      setRecoveryWarning(chart.tabWarning || saveDraft(chart.recoveryKey, saved ? null : draft));
    } else {
      drafts.current.delete(key);
      setRecoveryWarning(chart.tabWarning || '');
    }
  }, [chart, selectedArrangementId, notes, anchors, pulseChoice, revision, undoStack, redoStack]);

  useEffect(() => {
    const warn = (event) => {
      if (![...drafts.current.values()].some((d) => !d.revision.source && !exportedRevisions.current.has(d.revision))) return;
      event.preventDefault();
      event.returnValue = true;
    };
    window.addEventListener('beforeunload', warn);
    return () => window.removeEventListener('beforeunload', warn);
  }, []);

  const loadChart = useCallback(
    async (chartId, arrId = '') => {
      if (!chartId) return;
      const generation = ++loadGeneration.current;
      setBusy(true);
      setErrorMsg('');
      setExportResult(null);
      setQaPlan(null);
      setPropagatedWindows([]);
      try {
        const headers = authHeaders();
        const qs = arrId ? `?arrangement_id=${encodeURIComponent(arrId)}` : '';
        const res = await fetch(`${apiBase}/api/studio/charts/${chartId}${qs}`, {
          headers,
        });
        if (!res.ok) throw new Error(`Failed to load chart (HTTP ${res.status})`);
        const data = await res.json();
        if (generation !== loadGeneration.current) return;
        const arrangement = data.arrangement_id || 'lead';
        data.recoveryKey = await draftKey(apiBase, headers, data, arrangement);
        data.snapshotScope = await snapshotScope(apiBase, headers, data);
        if (generation !== loadGeneration.current) return;
        const activeDraft = drafts.current.get(data.recoveryKey ?? JSON.stringify([chartId, arrangement]));
        const recovery = activeDraft ? { draft: activeDraft } : openTabDraft(data.recoveryKey, data);
        data.tabWarning = recovery.warning;
        const draft = recovery.draft;
        const base = (c) => JSON.stringify([c.source_sha256, c.notes, c.anchors, c.beats, c.meter_map, c.open_midi, c.capo]);
        if (draft && base(draft.chart) !== base(data)) {
          throw new Error('The source has changed. Reload to discard the local draft.');
        }
        setChart(draft?.chart ?? data);
        setRevision(draft?.revision ?? { source: true });
        setPulseChoice(draft?.pulseChoice ?? null);
        setSelectedArrangementId(arrangement);
        setDdLevel(5);
        setNotes(draft?.notes ?? data.notes ?? []);
        setAnchors(draft?.anchors ?? data.anchors ?? []);
        setUndoStack(draft?.undoStack ?? []);
        setRedoStack(draft?.redoStack ?? []);
        setSelectedNoteIds(new Set());
        setRegion(null);
        setOutputStem(`${data.artist} - ${data.title} (Studio)`);
        const firstNoteT = data.notes?.length ? Math.max(0, data.notes[0].t - 2) : 0;
        setWindowStart(Number(firstNoteT.toFixed(1)));
        const defaultStem =
          data.stems?.find((s) => s.default)?.id || data.stems?.[0]?.id || 'guitar';
        setActiveStem(defaultStem);
        setStatusMsg(!activeDraft && draft ? "Recovered the draft and available undo and redo steps from this tab." : `Loaded "${data.artist} — ${data.title}" (${data.notes?.length || 0} notes)`);
      } catch (err) {
        if (generation === loadGeneration.current) {
          setChart(null);
          setSelectedArrangementId('');
          setErrorMsg(err.message);
        }
      } finally {
        if (generation === loadGeneration.current) setBusy(false);
      }
    },
    [apiBase, authHeaders]
  );

  useEffect(() => {
    if (!selectedChartId) return undefined;
    const timer = setTimeout(() => {
      loadChart(selectedChartId);
    }, 0);
    return () => clearTimeout(timer);
  }, [selectedChartId, loadChart]);

  useEffect(() => {
    let cancelled = false;
    const controller = new AbortController();
    const player = audioRef.current;
    const loadStemAudio = async () => {
      setStemAudioUrl(null);
      if (!active || !selectedChartId || !activeStem) return;
      try {
        const res = await fetch(
          `${apiBase}/api/studio/charts/${selectedChartId}/stems/${activeStem}`,
          { headers: authHeaders(), signal: controller.signal }
        );
        if (!res.ok) return;
        const blob = await res.blob();
        if (cancelled) return;
        const url = URL.createObjectURL(blob);
        if (stemBlobUrlRef.current) {
          URL.revokeObjectURL(stemBlobUrlRef.current);
        }
        stemBlobUrlRef.current = url;
        setStemAudioUrl(url);
      } catch {
        /* stem preview optional in headless tests */
      }
    };
    loadStemAudio();
    return () => {
      cancelled = true;
      controller.abort();
      if (player) {
        player.pause();
        player.removeAttribute('src');
      }
      if (stemBlobUrlRef.current) {
        URL.revokeObjectURL(stemBlobUrlRef.current);
        stemBlobUrlRef.current = null;
      }
    };
  }, [apiBase, authHeaders, selectedChartId, activeStem, active]);

  useEffect(() => {
    return () => {
      if (stemBlobUrlRef.current) {
        URL.revokeObjectURL(stemBlobUrlRef.current);
      }
    };
  }, []);

  useEffect(() => {
    const audio = audioRef.current;
    if (!audio) return;
    audio.playbackRate = playbackRate;
  }, [playbackRate]);

  useEffect(() => {
    if (!isPlaying) return undefined;
    let rafId = 0;
    const tick = () => {
      const audio = audioRef.current;
      if (audio) {
        let t = audio.currentTime || 0;
        if (loopRegion && region && region.end > region.start && t >= region.end) {
          audio.currentTime = region.start;
          t = region.start;
        }
        setCurrentTime(t);
        if (followPlayhead) {
          const maxStart = Math.max(0, (chart?.duration || 60) - windowSpan);
          if (t < windowStart || t > windowStart + windowSpan * 0.85) {
            setWindowStart(Math.max(0, Math.min(maxStart, t - windowSpan * 0.2)));
          }
        }
      }
      rafId = requestAnimationFrame(tick);
    };
    rafId = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(rafId);
  }, [isPlaying, loopRegion, region, followPlayhead, chart, windowSpan, windowStart]);

  const handleSeek = useCallback((t) => {
    setCurrentTime(t);
    if (audioRef.current) {
      audioRef.current.currentTime = t;
    }
  }, []);

  const togglePlay = () => {
    const audio = audioRef.current;
    if (!audio) return;
    if (audio.paused) {
      if (loopRegion && region && (audio.currentTime < region.start || audio.currentTime >= region.end)) {
        audio.currentTime = region.start;
      }
      audio.play().catch(() => {});
      setIsPlaying(true);
    } else {
      audio.pause();
      setIsPlaying(false);
    }
  };

  const singleSelectedNote = useMemo(() => {
    if (selectedNoteIds.size !== 1) return null;
    const onlyId = Array.from(selectedNoteIds)[0];
    return notes.find((n) => n.id === onlyId) || null;
  }, [notes, selectedNoteIds]);

  const layerCounts = useMemo(() => {
    let lead = 0;
    let loop = 0;
    let buildRhythm = 0;
    let buildBass = 0;
    notes.forEach((n) => {
      if (n.layer === 'loop_accompaniment') loop += 1;
      else if (n.layer === 'loop_build_rhythm') buildRhythm += 1;
      else if (n.layer === 'loop_build_bass') buildBass += 1;
      else lead += 1;
    });
    return { lead, loop, buildRhythm, buildBass };
  }, [notes]);

  const displayedNotes = useMemo(() => {
    if (pulseChoice || notes !== chart?.notes || ddLevel >= 5 || !chart?.levels?.length) return notes;
    const tier = chart.levels.find((l) => Number(l.level) === Number(ddLevel));
    return tier?.notes || notes;
  }, [ddLevel, chart, notes, pulseChoice]);

  const downloadTextBlob = (content, filename, mimeType = 'application/xml') => {
    if (!content) return;
    const blob = new Blob([content], { type: mimeType });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    a.click();
    URL.revokeObjectURL(url);
  };

  const snapshot = { notes, anchors, pulseChoice, locks: [], editHistory: [], revision };

  const beginChange = () => {
    setUndoStack((prev) => pushUndoSnapshot(prev, snapshot));
    setRedoStack([]);
    setRevision({});
    setDdLevel(5);
    setExportResult(null);
    setQaPlan(null);
    setErrorMsg('');
  };

  const runEdit = async (action, extra = {}) => {
    if (!chart) return;
    setBusy(true);
    setErrorMsg('');
    try {
      const payload = {
        action,
        notes,
        source_sha256: chart.source_sha256,
        arrangement_id: selectedArrangementId,
        open_midi: chart.open_midi,
        note_ids: Array.from(selectedNoteIds),
        region_start: region ? region.start : null,
        region_end: region ? region.end : null,
        similarity_threshold: action === 'repeat_voicing' ? undefined : similarityThreshold,
        ...extra,
      };
      const res = await fetch(`${apiBase}/api/studio/charts/${chart.chart_id}/edit`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', ...authHeaders() },
        body: JSON.stringify(payload),
      });
      if (!res.ok) throw new Error(await failureMessage(res, `Edit "${action}" failed (HTTP ${res.status})`));
      const data = await res.json();
      if (activeRevision.current !== revision) return;
      if (action === 'repeat_voicing' && data.summary?.preview) return data.summary;
      if (data.summary?.blocked_reason) {
        setStatusMsg(data.summary.blocked_reason);
        return;
      }
      beginChange();
      setNotes(data.notes || []);
      setAnchors(data.anchors || []);
      if (action === 'remove_notes') {
        setSelectedNoteIds(new Set());
      }
      const winList =
        data.summary?.propagated_windows || data.summary?.matched_loop_windows || [];
      setPropagatedWindows(winList);
      setStatusMsg(
        `${action}: ${data.summary?.modified_count ?? 0} notes updated` +
          (winList.length ? ` across ${winList.length} matching phrase windows` : '')
      );
    } catch (err) {
      setErrorMsg(err.message);
    } finally {
      setBusy(false);
    }
  };

  const restore = (state) => {
    setExportResult(null);
    setNotes(state.notes);
    setAnchors(state.anchors);
    setPulseChoice(state.pulseChoice ?? null);
    setRevision(state.revision ?? {});
    setQaPlan(null);
    setErrorMsg('');
    setSelectedNoteIds(new Set());
    setPropagatedWindows([]);
    setDdLevel(5);
  };

  const handleUndo = () => {
    if (!undoStack.length) return;
    const prev = undoStack[undoStack.length - 1];
    setRedoStack((r) => [...r, snapshot]);
    setUndoStack((u) => u.slice(0, -1));
    restore(prev);
    setStatusMsg('Undid last studio edit');
  };

  const restoreSnapshot = (draft) => {
    if (activeRevision.current !== revision) throw Error('Draft changed. Restore again to confirm.');
    beginChange();
    restore(draft);
    setRegion(null);
    setStatusMsg('Restored a saved snapshot as one edit.');
  };

  const handleRedo = () => {
    if (!redoStack.length) return;
    const next = redoStack[redoStack.length - 1];
    setUndoStack((u) => [...u, snapshot]);
    setRedoStack((r) => r.slice(0, -1));
    restore(next);
    setStatusMsg('Redid studio edit');
  };

  const handleExport = async () => {
    if (!chart) return;
    setBusy(true);
    setErrorMsg('');
    try {
      const res = await fetch(`${apiBase}/api/studio/charts/${chart.chart_id}/export`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', ...authHeaders() },
        body: JSON.stringify({
          notes,
          source_sha256: chart.source_sha256,
          beats: beats ?? [],
          pulse_choice: pulseChoice,
          title: chart.title,
          artist: chart.artist,
          arrangement_id: selectedArrangementId || chart.arrangement_id || 'lead',
          arrangement_name: `${chart.arrangement_name || 'Lead Guitar'} (Studio)`,
          open_midi: chart.open_midi,
          capo: chart.capo || 0,
          include_loop_arrangement: includeLoopArrangement,
          sync_feedback: syncFeedback,
          output_stem: outputStem || undefined,
          qa_mode: qaMode,
        }),
      });
      if (!res.ok) throw new Error(await failureMessage(res, `Export failed (HTTP ${res.status})`));
      const data = await res.json();
      if (activeRevision.current !== revision) return;
      if (data?.validated !== true || !data.chart_id || !data.filename) {
        throw new Error('Studio could not confirm a validated export. Your draft is still available.');
      }
      exportedRevisions.current.add(revision);
      setRecoveryWarning(chart.tabWarning || saveDraft(chart.recoveryKey, null));
      setExportResult(data);
      if (data.sync_error) setErrorMsg(data.sync_error);
      setStatusMsg(
        `Validated & exported ${data.filename} (${data.note_count} notes)` +
          (data.synced_feedback_path ? ' + synced to FeedBack Library!' : '')
      );
      fetchCharts();
    } catch (err) {
      setErrorMsg(err.message);
    } finally {
      setBusy(false);
    }
  };

  const handleDownloadExport = async () => {
    if (!exportResult?.chart_id) return;
    setBusy(true);
    setErrorMsg('');
    try {
      const res = await fetch(
        `${apiBase}/api/studio/charts/${exportResult.chart_id}/download`,
        { headers: authHeaders() }
      );
      if (!res.ok) throw new Error(`Download failed (HTTP ${res.status})`);
      const blob = await res.blob();
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = exportResult.filename || 'studio-chart.feedpak';
      a.click();
      URL.revokeObjectURL(url);
    } catch (err) {
      setErrorMsg(err.message);
    } finally {
      setBusy(false);
    }
  };

  const isPreviewTier = !pulseChoice && notes === chart?.notes && ddLevel < 5 && Boolean(chart?.levels?.length);
  const hasSelection = !isPreviewTier && (selectedNoteIds.size > 0 || Boolean(region));
  const maxScroll = Math.max(0, (chart?.duration || 60) - windowSpan);

  const inspectTime = (time, leadIn = 1) => {
    if (region && (time < region.start || time >= region.end)) setLoopRegion(false);
    handleSeek(time);
    setWindowStart(Math.max(0, Math.min(maxScroll, time - leadIn)));
  };

  return (
    <main className="main-content" data-testid="chart-studio-view">
      <section className="glass-panel" style={{ padding: '20px', display: 'flex', flexDirection: 'column', gap: '16px' }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '12px' }}>
          <div>
            <h2 style={{ margin: 0, fontSize: '1.35rem' }}>🎛️ Interactive Collaborative Chart Studio</h2>
            <p style={{ color: '#a0a0c0', fontSize: '0.88rem', marginTop: '4px' }}>
              Highlight notes or drag-select phrases, propagate fret-box anchors &amp; loop templates across the song, and export validated <code>.feedpak</code> charts.
            </p>
          </div>
          <div style={{ display: 'flex', gap: '8px', alignItems: 'center', flexWrap: 'wrap' }}>
            <select
              disabled={busy}
              aria-label="Select chart"
              value={selectedChartId}
              onChange={(e) => setSelectedChartId(e.target.value)}
              style={{
                background: '#121220',
                color: '#fff',
                border: '1px solid rgba(255,255,255,0.16)',
                borderRadius: '8px',
                padding: '8px 12px',
                minWidth: '280px',
              }}
            >
              {charts.length === 0 && <option value="">No .feedpak charts found</option>}
              {charts.map((c) => (
                <option key={c.chart_id} value={c.chart_id}>
                  {c.artist} — {c.title} ({c.note_count} notes · {c.source_dir})
                </option>
              ))}
            </select>
            <button type="button" className="btn-tab" onClick={fetchCharts} disabled={busy}>
              🔄 Refresh
            </button>
            <button type="button" className="btn-tab" onClick={handleUndo} disabled={!undoStack.length || busy}>
              ↩️ Undo ({undoStack.length})
            </button>
            <button type="button" className="btn-tab" onClick={handleRedo} disabled={!redoStack.length || busy}>
              ↪️ Redo
            </button>
          </div>
        </div>

        {recoveryWarning && <div role="alert">{recoveryWarning}</div>}
        {errorMsg && (
          <div style={{ background: 'rgba(255,0,85,0.15)', border: '1px solid #ff0055', borderRadius: '8px', padding: '10px 14px', color: '#ffb3c6' }}>
            {errorMsg}
          </div>
        )}
        {statusMsg && (
          <div style={{ background: 'rgba(0,240,255,0.08)', border: '1px solid rgba(0,240,255,0.3)', borderRadius: '8px', padding: '8px 14px', color: '#b8f7ff', fontSize: '0.88rem' }}>
            {statusMsg}
          </div>
        )}

        {chart && (
          <>
            <div style={{ display: 'flex', flexWrap: 'wrap', gap: '10px', alignItems: 'center', background: 'rgba(0,0,0,0.35)', padding: '10px 14px', borderRadius: '10px' }}>
              <button type="button" className="btn-tab active" onClick={togglePlay}>
                {isPlaying ? '⏸ Pause' : '▶ Play'}
              </button>
              <audio
                ref={audioRef}
                src={stemAudioUrl || undefined}
                onEnded={() => setIsPlaying(false)}
                onPause={() => setIsPlaying(false)}
                onPlay={() => setIsPlaying(true)}
                style={{ height: '32px', maxWidth: '240px' }}
                controls
              />
              <label style={{ fontSize: '0.82rem', color: '#a0a0c0' }}>
                Stem:{' '}
                <select
                  aria-label="Audio stem"
                  value={activeStem}
                  onChange={(e) => setActiveStem(e.target.value)}
                  style={{ background: '#121220', color: '#fff', border: '1px solid rgba(255,255,255,0.15)', borderRadius: '6px', padding: '4px 8px' }}
                >
                  {(chart.stems || []).map((st) => (
                    <option key={st.id} value={st.id}>
                      {st.id}
                    </option>
                  ))}
                </select>
              </label>
              {(chart.arrangements || []).length > 1 && (
                <label style={{ fontSize: '0.82rem', color: '#a0a0c0' }}>
                  Arrangement:{' '}
                  <select
                    disabled={busy}
                    aria-label="Arrangement"
                    value={selectedArrangementId}
                    onChange={(e) => loadChart(selectedChartId, e.target.value)}
                    style={{ background: '#121220', color: '#fff', border: '1px solid rgba(255,255,255,0.15)', borderRadius: '6px', padding: '4px 8px' }}
                  >
                    {(chart.arrangements || []).map((arr) => (
                      <option key={arr.id} value={arr.id}>
                        {arr.name}
                      </option>
                    ))}
                  </select>
                </label>
              )}
              {!revision.source && (
                <span role="status">{exportResult ? 'Exported' : 'Local draft · Export to save'} · Full difficulty only</span>
              )}
              {!pulseChoice && notes === chart.notes && (chart.levels || []).length > 0 && (
                <label style={{ fontSize: '0.82rem', color: '#a0a0c0' }}>
                  DD Tier:{' '}
                  <select
                    aria-label="Dynamic difficulty level"
                    value={ddLevel}
                    onChange={(e) => setDdLevel(Number(e.target.value))}
                    style={{ background: '#121220', color: '#fff', border: '1px solid rgba(255,255,255,0.15)', borderRadius: '6px', padding: '4px 8px' }}
                  >
                    {(chart.levels || []).map((lvl) => (
                      <option key={lvl.level} value={lvl.level}>
                        L{lvl.level}: {lvl.name} ({lvl.note_count})
                      </option>
                    ))}
                  </select>
                </label>
              )}
              <label style={{ fontSize: '0.82rem', color: '#a0a0c0' }}>
                Speed:{' '}
                <select
                  aria-label="Playback speed"
                  value={playbackRate}
                  onChange={(e) => setPlaybackRate(Number(e.target.value))}
                  style={{ background: '#121220', color: '#fff', border: '1px solid rgba(255,255,255,0.15)', borderRadius: '6px', padding: '4px 8px' }}
                >
                  <option value={0.5}>0.5×</option>
                  <option value={0.75}>0.75×</option>
                  <option value={1}>1.0×</option>
                </select>
              </label>
              <label style={{ fontSize: '0.82rem', color: '#a0a0c0', display: 'flex', alignItems: 'center', gap: '4px' }}>
                <input
                  type="checkbox"
                  checked={loopRegion}
                  onChange={(e) => setLoopRegion(e.target.checked)}
                />
                Loop Region
              </label>
              <label style={{ fontSize: '0.82rem', color: '#a0a0c0', display: 'flex', alignItems: 'center', gap: '4px' }}>
                <input
                  type="checkbox"
                  checked={followPlayhead}
                  onChange={(e) => setFollowPlayhead(e.target.checked)}
                />
                Follow
              </label>
              <div style={{ marginLeft: 'auto', display: 'flex', gap: '4px' }}>
                {['both', 'fret', 'note'].map((m) => (
                  <button
                    key={m}
                    type="button"
                    className={`btn-tab ${labelMode === m ? 'active' : ''}`}
                    onClick={() => setLabelMode(m)}
                  >
                    {m === 'both' ? 'Fret·Note' : m === 'fret' ? 'Fret' : 'Note'}
                  </button>
                ))}
              </div>
            </div>

            <DraftSnapshots key={chart.recoveryKey} chart={chart} state={snapshot} busy={busy}
              apiBase={apiBase} authHeaders={authHeaders} onRestore={restoreSnapshot} />
            {active && chart.pulse?.choices && (chart.pulse.locked || chart.pulse.choices.original) && (
              <PulseEditor key={JSON.stringify([chart.chart_id, selectedArrangementId, chart.source_sha256])}
                chart={chart} change={pulseChoice} audioRef={audioRef} clipOffset={0}
                busy={busy} playbackRate={playbackRate} windowStart={windowStart}
                onChange={choice => {
                  beginChange();
                  setPulseChoice(choice);
                  setStatusMsg('Pulse updated for this part. Export to save the grid.');
                }}
                onLoop={passage => {
                  setRegion(passage);
                  setSelectedNoteIds(new Set());
                  setLoopRegion(true);
                  handleSeek(passage.start);
                  setWindowStart(Math.min(maxScroll, passage.start));
                }}
                onSeek={time => inspectTime(time, 0)}
              />
            )}
            {!pulseChoice && chart.meter_map?.time_signature_events?.length > 0 && (
              <div role="group" aria-label="Time signatures" style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
                {chart.meter_map.time_signature_events.map(event => (
                  <button key={event.time} type="button" className="btn-tab" onClick={() => inspectTime(event.time)}>
                    Bar {event.measure} · {event.numerator}/{event.denominator}
                  </button>
                ))}
              </div>
            )}

            {(chart.sections || []).length > 1 && (
              <div style={{ display: 'flex', flexWrap: 'wrap', gap: '6px', alignItems: 'center', fontSize: '0.78rem' }}>
                <span style={{ color: '#a0a0c0' }}>Sections:</span>
                {(chart.sections || []).map((sec, idx) => {
                  const t0 = Number(sec.time || 0);
                  const t1 =
                    idx + 1 < chart.sections.length
                      ? Number(chart.sections[idx + 1].time)
                      : Number(chart.duration || t0 + 12);
                  return (
                    <button
                      key={`${sec.name}-${sec.number}-${t0}`}
                      type="button"
                      className="btn-tab"
                      style={{ padding: '3px 8px', fontSize: '0.76rem' }}
                      onClick={() => {
                        handleSeek(t0);
                        setWindowStart(Math.max(0, Math.min(maxScroll, t0)));
                        setSelectedNoteIds(new Set());
                        setRegion({ start: t0, end: t1 });
                      }}
                    >
                      {sec.name} {sec.number} ({t0.toFixed(0)}s)
                    </button>
                  );
                })}
              </div>
            )}

            <InteractiveTabCanvas
              notes={displayedNotes}
              openMidi={chart.open_midi}
              beats={beats || []}
              anchors={anchors}
              duration={chart.duration || 60}
              currentTime={currentTime}
              windowStart={windowStart}
              windowSpan={windowSpan}
              labelMode={labelMode}
              selectedNoteIds={selectedNoteIds}
              region={region}
              propagatedWindows={propagatedWindows}
              onSelectNoteIds={setSelectedNoteIds}
              onSelectRegion={setRegion}
              onSeek={handleSeek}
            />

            <div style={{ display: 'flex', gap: '14px', alignItems: 'center', fontSize: '0.82rem', color: '#a0a0c0' }}>
              <label style={{ flex: 1, display: 'flex', alignItems: 'center', gap: '8px' }}>
                Timeline ({windowStart.toFixed(1)}s):
                <input
                  aria-label="Timeline position"
                  type="range"
                  min={0}
                  max={maxScroll}
                  step={0.5}
                  value={Math.min(windowStart, maxScroll)}
                  onChange={(e) => setWindowStart(Number(e.target.value))}
                  style={{ flex: 1 }}
                />
              </label>
              <label style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
                Zoom ({windowSpan}s):
                <input
                  aria-label="Timeline zoom"
                  type="range"
                  min={4}
                  max={32}
                  step={2}
                  value={windowSpan}
                  onChange={(e) => setWindowSpan(Number(e.target.value))}
                />
              </label>
              <span>
                Selected: <strong>{selectedNoteIds.size}</strong>
                {region ? ` [${region.start.toFixed(2)}s–${region.end.toFixed(2)}s]` : ''} · Lead:{' '}
                <strong>{layerCounts.lead}</strong> · Loop Build (Rhy/Bass):{' '}
                <strong>{layerCounts.buildRhythm}/{layerCounts.buildBass}</strong> · Loop Bed:{' '}
                <strong>{layerCounts.loop}</strong>
              </span>
            </div>

            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(290px, 1fr))', gap: '14px' }}>
              <div style={{ background: 'rgba(255,255,255,0.03)', border: '1px solid rgba(255,255,255,0.08)', borderRadius: '10px', padding: '14px', display: 'flex', flexDirection: 'column', gap: '10px' }}>
                <h3 style={{ margin: 0, fontSize: '0.98rem' }}>✂️ Direct Note &amp; Region Actions</h3>
                <div style={{ display: 'flex', flexWrap: 'wrap', gap: '8px' }}>
                  <button type="button" className="btn-tab" disabled={!hasSelection || busy} onClick={() => runEdit('remove_notes')}>
                    🗑️ Remove
                  </button>
                  <button type="button" className="btn-tab" disabled={!hasSelection || busy} onClick={() => runEdit('shift_octave', { delta_semitones: -12 })}>
                    ⬇️ -1 Oct
                  </button>
                  <button type="button" className="btn-tab" disabled={!hasSelection || busy} onClick={() => runEdit('shift_octave', { delta_semitones: 12 })}>
                    ⬆️ +1 Oct
                  </button>
                  <button type="button" className="btn-tab" disabled={!hasSelection || busy} onClick={() => runEdit('change_string_fret')}>
                    🎸 Cycle Voicing
                  </button>
                  <button type="button" className="btn-tab" disabled={busy || isPreviewTier} title="Exact-pitch idiomatic chord revoicing" onClick={() => runEdit('naturalize_chords', { allow_cluster_simplification: false })}>
                    🎶 Naturalize Chords · {hasSelection ? (region ? 'Region' : 'Selected notes') : 'Whole arrangement'}
                  </button>
                  <button type="button" className="btn-tab" disabled={busy || isPreviewTier} title="Simplify physically impossible >=3-note clusters" onClick={() => runEdit('naturalize_chords', { allow_cluster_simplification: true })}>
                    🧩 Simplify Clusters · {hasSelection ? (region ? 'Region' : 'Selected notes') : 'Whole arrangement'}
                  </button>
                  <button type="button" className="btn-tab" disabled={!hasSelection || busy} onClick={() => runEdit('set_layer', { layer: 'lead_foreground' })}>
                    🎯 Mark Lead
                  </button>
                  <button type="button" className="btn-tab" disabled={!hasSelection || busy} onClick={() => runEdit('set_layer', { layer: 'loop_build_rhythm' })}>
                    🟡 Loop-Build Rhythm
                  </button>
                  <button type="button" className="btn-tab" disabled={!hasSelection || busy} onClick={() => runEdit('set_layer', { layer: 'loop_build_bass' })}>
                    🟢 Loop-Build Bass
                  </button>
                  <button type="button" className="btn-tab" disabled={!hasSelection || busy} onClick={() => runEdit('set_layer', { layer: 'loop_accompaniment' })}>
                    🔁 Mark Loop Bed
                  </button>
                  {layerCounts.loop > 0 && (
                    <button type="button" className="btn-tab" disabled={busy} onClick={() => runEdit('delete_layer', { layer: 'loop_accompaniment' })}>
                      🧹 Prune All Loop ({layerCounts.loop})
                    </button>
                  )}
                </div>

                {singleSelectedNote && (
                  <div style={{ fontSize: '0.82rem', color: '#c8d0e8', borderTop: '1px solid rgba(255,255,255,0.08)', paddingTop: '8px' }}>
                    Pitch-locked positions for <strong>{singleSelectedNote.noteName}</strong> (MIDI {singleSelectedNote.midi}):
                    <div style={{ display: 'flex', flexWrap: 'wrap', gap: '6px', marginTop: '6px' }}>
                      {(singleSelectedNote.valid_positions || []).map(([s, f]) => {
                        const isCur = s === singleSelectedNote.string && f === singleSelectedNote.fret;
                        return (
                          <button
                            key={`${s}-${f}`}
                            type="button"
                            className={`btn-tab ${isCur ? 'active' : ''}`}
                            disabled={busy || isCur}
                            onClick={() =>
                              runEdit('change_string_fret', { target_string: s, target_fret: f })
                            }
                          >
                            {stringLabel(s, chart.open_midi)} f{f}
                          </button>
                        );
                      })}
                    </div>
                  </div>
                )}
              </div>

              <div style={{ background: 'rgba(255,255,255,0.03)', border: '1px solid rgba(255,255,255,0.08)', borderRadius: '10px', padding: '14px', display: 'flex', flexDirection: 'column', gap: '10px' }}>
                <h3 style={{ margin: 0, fontSize: '0.98rem' }}>🧲 Song-Wide Anchor &amp; Loop Propagation</h3>
                <label style={{ fontSize: '0.82rem', color: '#a0a0c0', display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: '8px' }}>
                  <span>
                    Target Fret Box: <strong>f{Math.max(1, Math.round(anchorCenter - 1.5))}–{Math.round(anchorCenter + 1.5)}</strong> ({anchorCenter.toFixed(1)})
                  </span>
                  <input
                    aria-label="Target fret center"
                    type="range"
                    min={1}
                    max={18}
                    step={0.5}
                    value={anchorCenter}
                    onChange={(e) => setAnchorCenter(Number(e.target.value))}
                  />
                </label>
                <label style={{ fontSize: '0.82rem', color: '#a0a0c0', display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: '8px' }}>
                  <span>
                    Chroma Similarity: <strong>{Math.round(similarityThreshold * 100)}%</strong>
                  </span>
                  <input
                    aria-label="Similarity threshold"
                    type="range"
                    min={0.6}
                    max={0.95}
                    step={0.01}
                    value={similarityThreshold}
                    onChange={(e) => setSimilarityThreshold(Number(e.target.value))}
                  />
                </label>
                <div style={{ display: 'flex', gap: '8px', flexWrap: 'wrap' }}>
                  <button
                    type="button"
                    className="btn-tab active"
                    disabled={!hasSelection || busy}
                    onClick={() => runEdit('propagate_fret_anchor', { target_fret_center: anchorCenter })}
                  >
                    🧲 Propagate Fret-Box Anchor
                  </button>
                  <button
                    type="button"
                    className="btn-tab"
                    disabled={!hasSelection || busy}
                    onClick={() => runEdit('propagate_loop_template')}
                  >
                    🔄 Propagate Loop Template
                  </button>
                </div>
                <RepeatVoicing revision={revision} region={region} selection={selectedNoteIds}
                  disabled={!hasSelection || busy} runEdit={runEdit} onSeek={inspectTime} />
              </div>

              <div style={{ background: 'rgba(255,255,255,0.03)', border: '1px solid rgba(255,255,255,0.08)', borderRadius: '10px', padding: '14px', display: 'flex', flexDirection: 'column', gap: '10px' }}>
                <h3 style={{ margin: 0, fontSize: '0.98rem' }}>📦 One-Click Validated .feedpak Export</h3>
                <input
                  aria-label="Export filename"
                  type="text"
                  value={outputStem}
                  onChange={(e) => setOutputStem(e.target.value)}
                  placeholder="Artist - Title (Studio)"
                  style={{
                    background: '#121220',
                    color: '#fff',
                    border: '1px solid rgba(255,255,255,0.16)',
                    borderRadius: '8px',
                    padding: '7px 10px',
                    fontSize: '0.85rem',
                  }}
                />
                <label style={{ fontSize: '0.82rem', color: '#a0a0c0', display: 'flex', alignItems: 'center', gap: '6px' }}>
                  <input
                    type="checkbox"
                    checked={includeLoopArrangement}
                    onChange={(e) => setIncludeLoopArrangement(e.target.checked)}
                  />
                  Split Loop Layer into Separate Rhythm Arrangement
                </label>
                <label style={{ fontSize: '0.82rem', color: '#a0a0c0', display: 'flex', alignItems: 'center', gap: '6px' }}>
                  <input
                    type="checkbox"
                    checked={syncFeedback}
                    onChange={(e) => setSyncFeedback(e.target.checked)}
                  />
                  Sync Directly to FeedBack Library
                </label>
                <div style={{ display: 'flex', gap: '8px', flexWrap: 'wrap', alignItems: 'center', borderTop: '1px solid rgba(255,255,255,0.08)', paddingTop: '10px' }}>
                  <label style={{ fontSize: '0.82rem', color: '#a0a0c0', display: 'flex', alignItems: 'center', gap: '6px' }}>
                    QA Mode:
                    <select
                      aria-label="Stage 8-9 QA backend"
                      value={qaMode}
                      onChange={(e) => setQaMode(e.target.value)}
                      style={{ background: '#121220', color: '#fff', border: '1px solid rgba(255,255,255,0.16)', borderRadius: '6px', padding: '4px 8px' }}
                    >
                      <option value="none">None (ML + DSP only)</option>
                      <option value="local">Local QA plan</option>
                      <option value="frontier">Frontier review plan</option>
                      <option value="both">Both (Local + Frontier)</option>
                    </select>
                  </label>
                  <button
                    type="button"
                    className="btn-tab"
                    disabled={busy || !notes.length}
                    onClick={async () => {
                      if (!selectedChartId || !chart) return;
                      setBusy(true);
                      setErrorMsg('');
                      try {
                        const res = await fetch(
                          `${apiBase}/api/studio/charts/${selectedChartId}/qa-plan`,
                          {
                            method: 'POST',
                            headers: { 'Content-Type': 'application/json', ...authHeaders() },
                            body: JSON.stringify({
                              qa_mode: qaMode,
                              notes,
                              open_midi: chart.open_midi,
                              region_start: region ? region.start : null,
                              region_end: region ? region.end : null,
                              title: chart.title,
                              artist: chart.artist,
                            }),
                          }
                        );
                        if (!res.ok) throw new Error(`QA plan failed (HTTP ${res.status})`);
                        const data = await res.json();
                        setQaPlan(data);
                        setStatusMsg(
                          `QA audit (${data.qa_mode}): ${data.muddy_wound_count} high-fret wound notes, ${data.large_jump_count} large jumps, ${data.technique_tag_count} technique tags`
                        );
                      } catch (err) {
                        setErrorMsg(err.message);
                      } finally {
                        setBusy(false);
                      }
                    }}
                  >
                    🧠 Audit QA Plan
                  </button>
                </div>
                {qaPlan && (
                  <div style={{ fontSize: '0.78rem', color: '#c8d0e8', background: 'rgba(0,0,0,0.22)', borderRadius: '6px', padding: '8px 10px' }}>
                    <strong>QA Plan ({qaPlan.qa_mode}):</strong> {qaPlan.muddy_wound_count} muddy wound · {qaPlan.large_jump_count} jumps · {qaPlan.technique_tag_count} tech tags
                    {qaPlan.grip_flag_count !== undefined && (
                      <details>
                        <summary>{qaPlan.grip_flag_count} grip {qaPlan.grip_flag_count === 1 ? 'flag' : 'flags'}</summary>
                        {qaPlan.grip_flags?.length > 0 && (
                          <ul>
                            {qaPlan.grip_flags.map((grip) => (
                              <li key={grip.time}>
                                <button type="button" className="btn-tab" onClick={() => inspectTime(grip.time)}>
                                  {grip.time.toFixed(3)} s
                                </button>{' '}
                                {grip.duplicate_strings ? 'Same-string overlap' : `${grip.span}-fret span`}
                                {grip.carried_count > 0 ? ` · ${grip.carried_count} already ringing` : ''}
                                {grip.compact_assignments > 0 ? ' · Compact voicing available' : ''}
                              </li>
                            ))}
                          </ul>
                        )}
                      </details>
                    )}
                  </div>
                )}
                {exportResult?.musicxml && (
                  <ConversionReport format="MusicXML" report={exportResult.musicxml_report?.interchange} />
                )}
                <div style={{ display: 'flex', gap: '8px', flexWrap: 'wrap', alignItems: 'center' }}>
                  <button type="button" className="btn-tab active" disabled={busy || !notes.length} onClick={handleExport}>
                    ✅ Validate &amp; Export .feedpak
                  </button>
                  {exportResult && (
                    <button
                      type="button"
                      className="btn-tab"
                      disabled={busy}
                      onClick={handleDownloadExport}
                    >
                      ⬇ Download ({Math.round(exportResult.bytes / 1024)} KB)
                    </button>
                  )}
                  {exportResult?.musicxml && (
                    <button
                      type="button"
                      className="btn-tab"
                      onClick={() =>
                        downloadTextBlob(
                          exportResult.musicxml,
                          `${outputStem || 'lead'}.musicxml`
                        )
                      }
                    >
                      ⬇ Guitar Pro .musicxml
                    </button>
                  )}
                </div>
              </div>
            </div>
          </>
        )}
      </section>
    </main>
  );
}
