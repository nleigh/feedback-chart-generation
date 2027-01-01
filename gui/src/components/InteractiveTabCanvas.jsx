import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { stringLabel } from '../utils/studioHelpers';

const STRING_COLORS = [
  '#e74c3c',
  '#f1c40f',
  '#3498db',
  '#e67e22',
  '#2ecc71',
  '#9b59b6',
];

export default function InteractiveTabCanvas({
  notes = [],
  openMidi,
  beats = [],
  anchors = [],
  duration = 60,
  currentTime = 0,
  windowStart = 0,
  windowSpan = 16,
  labelMode = 'both',
  selectedNoteIds = new Set(),
  region = null,
  propagatedWindows = [],
  onSelectNoteIds,
  onSelectRegion,
  onSeek,
}) {
  const canvasRef = useRef(null);
  const [dragState, setDragState] = useState(null);
  const dragRef = useRef(null);

  const stringCount = openMidi?.length === 4 ? 4 : 6;
  const labelWidth = 54;
  const topPad = 28;
  const bottomPad = 24;

  const visibleNotes = useMemo(() => {
    const t0 = windowStart;
    const t1 = windowStart + windowSpan;
    return notes.filter((n) => n.t + (n.d || 0.1) >= t0 - 0.5 && n.t <= t1 + 0.5);
  }, [notes, windowStart, windowSpan]);

  const xToTime = useCallback(
    (x, width) => {
      const plotW = Math.max(100, width - labelWidth - 14);
      const frac = Math.max(0, Math.min(1, (x - labelWidth) / plotW));
      return windowStart + frac * windowSpan;
    },
    [windowStart, windowSpan]
  );

  const timeToX = useCallback(
    (t, width) => {
      const plotW = Math.max(100, width - labelWidth - 14);
      return labelWidth + ((t - windowStart) / Math.max(0.5, windowSpan)) * plotW;
    },
    [windowStart, windowSpan]
  );

  const stringToY = useCallback((stringIdx, height) => {
    const rowH = (height - topPad - bottomPad) / stringCount;
    return topPad + (stringCount - 1 - stringIdx) * rowH + rowH * 0.5;
  }, [stringCount]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const dpr = window.devicePixelRatio || 1;
    const width = canvas.clientWidth || 960;
    const height = canvas.clientHeight || 340;
    const targetW = Math.floor(width * dpr);
    const targetH = Math.floor(height * dpr);
    if (canvas.width !== targetW || canvas.height !== targetH) {
      canvas.width = targetW;
      canvas.height = targetH;
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    const t0 = windowStart;
    const t1 = windowStart + windowSpan;

    ctx.fillStyle = '#090d16';
    ctx.fillRect(0, 0, width, height);

    propagatedWindows.forEach((win) => {
      if (win.end < t0 || win.start > t1) return;
      const x1 = Math.max(labelWidth, timeToX(win.start, width));
      const x2 = Math.min(width - 14, timeToX(win.end, width));
      if (x2 <= x1) return;
      ctx.fillStyle = 'rgba(0, 255, 136, 0.08)';
      ctx.fillRect(x1, topPad, x2 - x1, height - topPad - bottomPad);
      ctx.strokeStyle = 'rgba(0, 255, 136, 0.35)';
      ctx.lineWidth = 1;
      ctx.strokeRect(x1, topPad, x2 - x1, height - topPad - bottomPad);
    });

    const activeRegion =
      dragState && Math.abs(dragState.endTime - dragState.startTime) >= 0.08
        ? {
            start: Math.min(dragState.startTime, dragState.endTime),
            end: Math.max(dragState.startTime, dragState.endTime),
          }
        : region;

    if (activeRegion && activeRegion.end > activeRegion.start) {
      const rx1 = Math.max(labelWidth, timeToX(activeRegion.start, width));
      const rx2 = Math.min(width - 14, timeToX(activeRegion.end, width));
      if (rx2 > rx1) {
        ctx.fillStyle = 'rgba(0, 240, 255, 0.14)';
        ctx.fillRect(rx1, topPad, rx2 - rx1, height - topPad - bottomPad);
        ctx.strokeStyle = '#00f0ff';
        ctx.lineWidth = 1.5;
        ctx.strokeRect(rx1, topPad, rx2 - rx1, height - topPad - bottomPad);
      }
    }

    beats.forEach((b) => {
      if (b.time < t0 || b.time > t1) return;
      const bx = timeToX(b.time, width);
      const isMeasure = Number(b.measure) > 0;
      ctx.strokeStyle = isMeasure
        ? 'rgba(88, 166, 255, 0.32)'
        : 'rgba(255, 255, 255, 0.07)';
      ctx.lineWidth = isMeasure ? 1.2 : 1;
      ctx.beginPath();
      ctx.moveTo(bx, topPad);
      ctx.lineTo(bx, height - bottomPad);
      ctx.stroke();
      if (isMeasure) {
        ctx.fillStyle = '#79c0ff';
        ctx.font = '600 10px JetBrains Mono, monospace';
        ctx.textAlign = 'left';
        ctx.fillText(`M${b.measure}`, bx + 3, 16);
      }
    });

    anchors.forEach((anc) => {
      if (anc.time < t0 || anc.time > t1) return;
      const ax = timeToX(anc.time, width);
      ctx.fillStyle = 'rgba(139, 34, 255, 0.85)';
      ctx.font = '600 10px JetBrains Mono, monospace';
      ctx.textAlign = 'left';
      ctx.fillText(`f${anc.fret}-${anc.fret + (anc.width || 4) - 1}`, ax + 2, height - 8);
    });

    for (let s = 0; s < stringCount; s += 1) {
      const y = stringToY(s, height);
      ctx.strokeStyle = `${STRING_COLORS[s]}44`;
      ctx.lineWidth = 1.5 + (stringCount - 1 - s) * 0.25;
      ctx.beginPath();
      ctx.moveTo(labelWidth, y);
      ctx.lineTo(width - 14, y);
      ctx.stroke();

      ctx.fillStyle = STRING_COLORS[s];
      ctx.font = '700 12px JetBrains Mono, monospace';
      ctx.textAlign = 'right';
      ctx.textBaseline = 'middle';
      ctx.fillText(stringLabel(s, openMidi), labelWidth - 10, y);
    }

    visibleNotes.forEach((n) => {
      const x1 = Math.max(labelWidth, timeToX(n.t, width));
      const x2 = Math.min(
        width - 14,
        Math.max(x1 + 32, timeToX(n.t + Math.max(0.08, n.d || 0.1), width))
      );
      if (x2 < labelWidth || x1 > width - 14) return;

      const y = stringToY(n.string, height);
      const isSelected = selectedNoteIds.has(n.id);
      const isLoop = n.layer === 'loop_accompaniment';
      const isBuildRhythm = n.layer === 'loop_build_rhythm';
      const isBuildBass = n.layer === 'loop_build_bass';
      const isVocal = n.layer === 'vocal_to_guitar';
      const isActive =
        currentTime >= n.t - 0.04 && currentTime <= n.t + Math.max(0.18, n.d || 0.1);
      const baseColor = STRING_COLORS[n.string] || '#00f0ff';

      ctx.save();
      ctx.fillStyle = isActive
        ? '#ffffff'
        : isLoop
          ? 'rgba(255, 170, 0, 0.28)'
          : isBuildBass
            ? 'rgba(0, 224, 184, 0.82)'
            : isBuildRhythm
              ? 'rgba(255, 179, 0, 0.85)'
              : baseColor;
      ctx.beginPath();
      ctx.roundRect(x1, y - 13, x2 - x1, 26, 5);
      ctx.fill();

      if (isSelected) {
        ctx.strokeStyle = '#00f0ff';
        ctx.lineWidth = 2.5;
        ctx.stroke();
      } else if (isBuildBass) {
        ctx.strokeStyle = '#00ffe1';
        ctx.lineWidth = 2;
        ctx.stroke();
      } else if (isBuildRhythm) {
        ctx.strokeStyle = '#ffe066';
        ctx.lineWidth = 2;
        ctx.stroke();
      } else if (isLoop) {
        ctx.setLineDash([4, 3]);
        ctx.strokeStyle = '#ffaa00';
        ctx.lineWidth = 1.5;
        ctx.stroke();
      }
      ctx.restore();

      const rolePrefix = isVocal ? 'V·' : isBuildBass ? 'B·' : isBuildRhythm ? 'R·' : '';
      const text =
        labelMode === 'fret'
          ? `${rolePrefix}${n.fret}`
          : labelMode === 'note'
            ? `${rolePrefix}${n.noteName}`
            : `${rolePrefix}${n.fret}·${n.noteName}`;

      ctx.fillStyle =
        isActive || isBuildBass || isBuildRhythm
          ? '#090d16'
          : isLoop
            ? '#ffd580'
            : '#ffffff';
      ctx.font = '700 11px JetBrains Mono, monospace';
      ctx.textAlign = 'left';
      ctx.textBaseline = 'middle';
      ctx.fillText(text, x1 + 5, y);
    });

    if (currentTime >= t0 && currentTime <= t1) {
      const px = timeToX(currentTime, width);
      ctx.strokeStyle = '#ff0055';
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(px, topPad - 8);
      ctx.lineTo(px, height - bottomPad + 4);
      ctx.stroke();
    }
  }, [
    anchors,
    beats,
    currentTime,
    dragState,
    labelMode,
    openMidi,
    stringCount,
    propagatedWindows,
    region,
    selectedNoteIds,
    stringToY,
    timeToX,
    visibleNotes,
    windowSpan,
    windowStart,
  ]);

  const hitTestNote = (x, y, width, height) => {
    for (let i = visibleNotes.length - 1; i >= 0; i -= 1) {
      const n = visibleNotes[i];
      const x1 = Math.max(labelWidth, timeToX(n.t, width));
      const x2 = Math.min(
        width - 14,
        Math.max(x1 + 32, timeToX(n.t + Math.max(0.08, n.d || 0.1), width))
      );
      const ny = stringToY(n.string, height);
      if (x >= x1 - 3 && x <= x2 + 3 && Math.abs(y - ny) <= 15) {
        return n;
      }
    }
    return null;
  };

  const handleMouseDown = (event) => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const x = event.clientX - rect.left;
    const y = event.clientY - rect.top;

    if (y < topPad) {
      const t = Math.max(0, Math.min(duration, xToTime(x, rect.width)));
      onSeek?.(t);
      return;
    }

    const hit = hitTestNote(x, y, rect.width, rect.height);
    if (hit) {
      const next = new Set(event.shiftKey ? selectedNoteIds : []);
      if (next.has(hit.id) && event.shiftKey) {
        next.delete(hit.id);
      } else {
        next.add(hit.id);
      }
      onSelectRegion?.(null);
      onSelectNoteIds?.(next);
      return;
    }

    const startT = Math.max(0, Math.min(duration, xToTime(x, rect.width)));
    const nextDrag = { startTime: startT, endTime: startT };
    dragRef.current = nextDrag;
    setDragState(nextDrag);
  };

  const handleMouseMove = (event) => {
    if (!dragRef.current) return;
    const canvas = canvasRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const x = event.clientX - rect.left;
    const endT = Math.max(0, Math.min(duration, xToTime(x, rect.width)));
    const nextDrag = { ...dragRef.current, endTime: endT };
    dragRef.current = nextDrag;
    setDragState(nextDrag);
  };

  const finishDrag = () => {
    const active = dragRef.current;
    dragRef.current = null;
    setDragState(null);
    if (!active) return;
    const lo = Math.min(active.startTime, active.endTime);
    const hi = Math.max(active.startTime, active.endTime);
    if (hi - lo < 0.08) {
      onSeek?.(lo);
      onSelectRegion?.(null);
      onSelectNoteIds?.(new Set());
      return;
    }
    const nextRegion = {
      start: Number(lo.toFixed(3)),
      end: Number(hi.toFixed(3)),
    };
    onSelectRegion?.(nextRegion);
    const inside = new Set(
      notes.filter((n) => n.t >= lo && n.t < hi).map((n) => n.id)
    );
    onSelectNoteIds?.(inside);
  };

  return (
    <div
      className="studio-canvas-wrap"
      style={{
        position: 'relative',
        width: '100%',
        height: '340px',
        borderRadius: '10px',
        overflow: 'hidden',
        border: '1px solid rgba(0, 240, 255, 0.25)',
        cursor: dragState ? 'col-resize' : 'crosshair',
        userSelect: 'none',
      }}
      data-testid="interactive-tab-canvas"
    >
      <canvas
        ref={canvasRef}
        style={{ width: '100%', height: '100%', display: 'block' }}
        onMouseDown={handleMouseDown}
        onMouseMove={handleMouseMove}
        onMouseUp={finishDrag}
        onMouseLeave={finishDrag}
      />
      <div
        style={{
          position: 'absolute',
          top: '4px',
          right: '10px',
          fontSize: '11px',
          color: '#a0a0c0',
          pointerEvents: 'none',
          fontFamily: 'JetBrains Mono, monospace',
        }}
      >
        Click note · Shift+Click multi · Drag box to highlight region · Click ruler to seek
      </div>
    </div>
  );
}
