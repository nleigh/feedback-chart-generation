import { useState, useRef, useEffect, useMemo } from 'react';

export function LogConsole({ logs = [], events = [], isLive = false, onClear }) {
  const [expandState, setExpandState] = useState('compact'); // 'collapsed', 'compact', 'expanded', 'fullscreen'
  const [levelFilter, setLevelFilter] = useState('ALL'); // 'ALL', 'INFO', 'WARNING', 'ERROR'
  const [searchQuery, setSearchQuery] = useState('');
  const [autoScroll, setAutoScroll] = useState(true);
  const [copyFeedback, setCopyFeedback] = useState(false);
  const [showHeartbeats, setShowHeartbeats] = useState(true);

  const scrollRef = useRef(null);

  // Combine logs and formatted event records
  const allLogEntries = useMemo(() => {
    const combined = [];

    // Add structured logs
    logs.forEach((log, index) => {
      combined.push({
        id: `log-${index}-${log.timestamp || index}`,
        timestamp: log.timestamp || new Date().toISOString(),
        level: (log.level || 'INFO').toUpperCase(),
        stage: log.stage || '',
        message: log.message || JSON.stringify(log),
        traceback: log.traceback,
        logger: log.logger,
      });
    });

    // Add events as log entries if not already present
    events.forEach((ev, index) => {
      combined.push({
        id: `ev-${index}-${ev.time || index}`,
        timestamp: ev.time ? new Date(ev.time).toISOString() : new Date().toISOString(),
        level: ev.type?.includes('error') ? 'ERROR' : 'INFO',
        stage: ev.type,
        message: `[Event: ${ev.type}] ${JSON.stringify(ev.data)}`,
        logger: 'pipeline.event',
      });
    });

    // Sort by timestamp
    return combined.sort((a, b) => new Date(a.timestamp) - new Date(b.timestamp));
  }, [logs, events]);

  // Filtered log entries
  const filteredLogs = useMemo(() => {
    return allLogEntries.filter((item) => {
      if (!showHeartbeats && (item.stage === 'heartbeat' || item.message.includes('heartbeat'))) {
        return false;
      }
      if (levelFilter !== 'ALL') {
        const itemLevel = item.level.toUpperCase();
        if (levelFilter === 'WARN' && !itemLevel.includes('WARN')) return false;
        if (levelFilter === 'ERROR' && !itemLevel.includes('ERR')) return false;
        if (levelFilter === 'INFO' && itemLevel !== 'INFO') return false;
      }
      if (searchQuery.trim()) {
        const q = searchQuery.toLowerCase();
        const matchMessage = item.message.toLowerCase().includes(q);
        const matchStage = item.stage.toLowerCase().includes(q);
        const matchLogger = (item.logger || '').toLowerCase().includes(q);
        return matchMessage || matchStage || matchLogger;
      }
      return true;
    });
  }, [allLogEntries, levelFilter, searchQuery, showHeartbeats]);

  // Auto-scroll to bottom on new logs
  useEffect(() => {
    if (autoScroll && scrollRef.current && expandState !== 'collapsed') {
      scrollRef.current.scrollTop = scrollRef.current.scrollHeight;
    }
  }, [filteredLogs, autoScroll, expandState]);

  const handleCopy = () => {
    const text = filteredLogs
      .map((l) => `[${l.timestamp}] [${l.level}] [${l.stage || 'root'}] ${l.message}`)
      .join('\n');
    navigator.clipboard.writeText(text);
    setCopyFeedback(true);
    setTimeout(() => setCopyFeedback(false), 2000);
  };

  const handleDownload = () => {
    const text = filteredLogs
      .map((l) => `[${l.timestamp}] [${l.level}] [${l.stage || 'root'}] ${l.message}`)
      .join('\n');
    const blob = new Blob([text], { type: 'text/plain' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = `pipeline-${new Date().toISOString().replace(/[:.]/g, '-')}.log`;
    link.click();
    URL.revokeObjectURL(url);
  };

  const counts = useMemo(() => {
    let info = 0;
    let warn = 0;
    let error = 0;
    allLogEntries.forEach((l) => {
      const lvl = l.level.toUpperCase();
      if (lvl.includes('ERR')) error++;
      else if (lvl.includes('WARN')) warn++;
      else info++;
    });
    return { all: allLogEntries.length, info, warn, error };
  }, [allLogEntries]);

  if (expandState === 'collapsed') {
    return (
      <div
        className="log-console collapsed"
        onClick={() => setExpandState('compact')}
        role="button"
        tabIndex={0}
        onKeyDown={(e) => {
          if (e.key === 'Enter' || e.key === ' ') setExpandState('compact');
        }}
      >
        <div className="collapsed-bar">
          <span className="console-icon">📜</span>
          <span className="collapsed-title">Execution Logs ({allLogEntries.length} lines)</span>
          {isLive && <span className="live-indicator">LIVE</span>}
          <div className="collapsed-pills">
            {counts.error > 0 && <span className="pill-error">{counts.error} Errors</span>}
            {counts.warn > 0 && <span className="pill-warn">{counts.warn} Warnings</span>}
          </div>
          <span className="expand-hint">Click to expand ▲</span>
        </div>
      </div>
    );
  }

  return (
    <div className={`log-console ${expandState}`}>
      {/* Top Toolbar */}
      <div className="console-toolbar">
        <div className="toolbar-left">
          <span className="console-icon">📜</span>
          <span className="console-title">Live Pipeline Logs</span>
          {isLive && <span className="live-badge">STREAMING</span>}

          {/* Filter Pills */}
          <div className="filter-pills">
            <button
              type="button"
              className={`pill ${levelFilter === 'ALL' ? 'active' : ''}`}
              onClick={() => setLevelFilter('ALL')}
            >
              ALL ({counts.all})
            </button>
            <button
              type="button"
              className={`pill pill-info ${levelFilter === 'INFO' ? 'active' : ''}`}
              onClick={() => setLevelFilter('INFO')}
            >
              INFO ({counts.info})
            </button>
            <button
              type="button"
              className={`pill pill-warn ${levelFilter === 'WARN' ? 'active' : ''}`}
              onClick={() => setLevelFilter('WARN')}
            >
              WARN ({counts.warn})
            </button>
            <button
              type="button"
              className={`pill pill-error ${levelFilter === 'ERROR' ? 'active' : ''}`}
              onClick={() => setLevelFilter('ERROR')}
            >
              ERROR ({counts.error})
            </button>
          </div>
        </div>

        <div className="toolbar-right">
          {/* Search Box */}
          <div className="search-box">
            <span className="search-icon">🔍</span>
            <input
              type="text"
              placeholder="Search logs..."
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              className="search-input"
            />
            {searchQuery && (
              <button
                type="button"
                className="btn-clear-search"
                onClick={() => setSearchQuery('')}
              >
                ✕
              </button>
            )}
          </div>

          {/* Autoscroll */}
          <button
            type="button"
            className={`tool-btn ${autoScroll ? 'active' : ''}`}
            onClick={() => setAutoScroll(!autoScroll)}
            title="Toggle Auto Scroll"
          >
            ⬇️ Auto-Scroll
          </button>

          <button
            type="button"
            className={`tool-btn ${showHeartbeats ? 'active' : ''}`}
            onClick={() => setShowHeartbeats(!showHeartbeats)}
            title="Toggle 10s heartbeat lines"
          >
            💓 Heartbeats
          </button>

          {/* Copy */}
          <button
            type="button"
            className="tool-btn"
            onClick={handleCopy}
            title="Copy all logs"
          >
            {copyFeedback ? '✓ Copied!' : '📋 Copy'}
          </button>

          {/* Download */}
          <button
            type="button"
            className="tool-btn"
            onClick={handleDownload}
            title="Download log file"
          >
            💾 Export
          </button>

          {/* Clear */}
          {onClear && (
            <button
              type="button"
              className="tool-btn"
              onClick={onClear}
              title="Clear console"
            >
              🧹 Clear
            </button>
          )}

          {/* Window size buttons */}
          <div className="size-controls">
            <button
              type="button"
              className={`size-btn ${expandState === 'compact' ? 'active' : ''}`}
              onClick={() => setExpandState('compact')}
              title="Compact View"
            >
              ▪
            </button>
            <button
              type="button"
              className={`size-btn ${expandState === 'expanded' ? 'active' : ''}`}
              onClick={() => setExpandState('expanded')}
              title="Expanded View"
            >
              ◼
            </button>
            <button
              type="button"
              className={`size-btn ${expandState === 'fullscreen' ? 'active' : ''}`}
              onClick={() => setExpandState('fullscreen')}
              title="Fullscreen View"
            >
              ⛶
            </button>
            <button
              type="button"
              className="size-btn close"
              onClick={() => setExpandState('collapsed')}
              title="Collapse"
            >
              ▼
            </button>
          </div>
        </div>
      </div>

      {/* Terminal View */}
      <div className="terminal-screen" ref={scrollRef}>
        {filteredLogs.length === 0 ? (
          <div className="terminal-empty">
            {searchQuery
              ? `No log records matching "${searchQuery}"`
              : 'No log output recorded yet. Waiting for pipeline execution...'}
          </div>
        ) : (
          filteredLogs.map((log) => {
            const isError = log.level.includes('ERR');
            const isWarn = log.level.includes('WARN');
            return (
              <div
                key={log.id}
                className={`log-line ${isError ? 'level-error' : isWarn ? 'level-warn' : 'level-info'}`}
              >
                <span className="log-time">
                  {new Date(log.timestamp).toLocaleTimeString()}
                </span>
                <span className={`log-badge badge-${log.level.toLowerCase()}`}>
                  {log.level}
                </span>
                {log.stage && <span className="log-stage">[{log.stage}]</span>}
                <span className="log-message">{log.message}</span>
                {log.traceback && (
                  <pre className="log-traceback">{log.traceback}</pre>
                )}
              </div>
            );
          })
        )}
      </div>
    </div>
  );
}

export default LogConsole;
