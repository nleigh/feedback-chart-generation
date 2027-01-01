import { useEffect, useMemo, useRef, useState } from 'react';

const labels = { saved: 'Saved pulse', original: 'Original', half: 'Half time', half_odd: 'Half time · offbeat', double: 'Double time', restore: 'Restore original' };
function label(name) {
  return labels[name] ?? 'Downbeat on beat ' + name.slice(4);
}
const row = { display: 'flex', alignItems: 'center', flexWrap: 'wrap', gap: 8, marginTop: 10 };

function barMap(grid, markers) {
  const bars = [];
  let start = -1;
  let marker = 0;
  let quarterIntervals = 0;
  grid.forEach((beat, index) => {
    if (start >= 0) {
      const previous = grid[index - 1].time;
      while (marker + 1 < markers.length && markers[marker + 1].time <= previous + 0.0001) marker++;
      quarterIntervals += (beat.time - previous) * (markers[marker]?.denominator ?? 4) / 4;
    }
    if (beat.measure < 1) return;
    if (start >= 0) {
      const first = grid[start];
      const length = beat.time - first.time;
      bars.push({ ...first, start, length, bpm: (index - start) * 60 / quarterIntervals, end: index });
    }
    start = index;
    quarterIntervals = 0;
  });
  return bars;
}

function closestBar(bars, time) {
  const next = bars.findIndex(bar => bar.time >= time);
  if (next < 0) return bars.length - 1;
  if (next && time - bars[next - 1].time < bars[next].time - time) return next - 1;
  return next;
}

export default function PulseEditor(props) {
  const { change, chart: { pulse: { locked } } } = props;
  const confirmed = change || locked;
  const status = change === 'restore' ? 'Original restored' : confirmed ? label(confirmed) + ' locked' : 'Unlocked';
  const [open, setOpen] = useState(false);
  return (
    <details style={{ border: '1px solid #ffffff24', borderRadius: 8, fontSize: '0.85rem', padding: 12 }}
      onToggle={event => setOpen(event.currentTarget.open)}>
      <summary style={{ cursor: 'pointer' }}>Pulse &amp; bars · {status}</summary>
      <PulseControls key={change ?? 'current'} {...props} open={open} />
    </details>
  );
}

function PulseControls({ chart, change, onChange, audioRef, clipOffset, playbackRate, busy, onSeek, onLoop, windowStart, open }) {
  const { locked, reason } = chart.pulse;
  const choices = useMemo(() => locked
    ? { saved: chart.beats, ...chart.pulse.choices }
    : chart.pulse.choices, [chart, locked]);
  const [choice, setChoice] = useState(change || (locked ? 'saved' : 'original'));
  const [firstTap, setFirstTap] = useState(null);
  const [message, setMessage] = useState('');
  const context = useRef(null);
  const signatures = chart.meter_map?.time_signature_events;
  const maps = useMemo(() => {
    const markers = (signatures ?? [])
      .filter(event => Number.isInteger(event.denominator) && event.denominator > 0)
      .sort((a, b) => a.time - b.time);
    return Object.fromEntries(
      Object.entries(choices).map(([name, beats]) => [name, barMap(beats, markers)])
    );
  }, [choices, signatures]);
  const grid = choices[choice];
  const bars = maps[choice];
  const index = Math.max(0, closestBar(bars, windowStart));
  const visibleStart = Math.max(0, Math.min(index, bars.length - 5));

  const stop = () => {
    context.current?.close();
    context.current = null;
  };
  useEffect(() => {
    if (!open) stop();
    return stop;
  }, [open, playbackRate]);

  function twoBars() {
    const time = audioRef.current ? audioRef.current.currentTime + clipOffset : windowStart;
    const start = Math.min(closestBar(bars, time), bars.length - 2);
    return [bars[start], bars[start + 1]];
  }

  function loopBars() {
    stop();
    setFirstTap(null);
    const [first, second] = twoBars();
    onLoop({ start: first.time, end: grid[second.end].time });
    setMessage(`Selected bars ${first.measure}–${second.measure} for looping.`);
  }

  function select(name) {
    stop();
    setMessage('');
    setFirstTap(null);
    setChoice(name);
  }

  function tap() {
    if (!audioRef.current) return;
    const now = audioRef.current.currentTime + clipOffset;
    if (firstTap == null) {
      setFirstTap(now);
      setMessage('First bar at ' + now.toFixed(2) + ' s. Tap the next downbeat.');
      return;
    }
    setFirstTap(null);
    const span = now - firstTap;
    const ranked = Object.entries(maps).flatMap(([name, map]) => {
      const bar = map[closestBar(map, firstTap)];
      if (!bar || Math.abs(span / bar.length - 1) > 0.2) return [];
      const startError = Math.abs(firstTap - bar.time);
      const endError = Math.abs(now - (bar.time + bar.length));
      const beat = bar.length / (bar.end - bar.start);
      if (Math.max(startError, endError) > Math.min(0.2, beat * 0.45)) return [];
      return [{ name, error: startError + endError }];
    }).sort((a, b) => a.error - b.error);
    if (!ranked.length) {
      setMessage('No matching downbeats. Tap two successive downbeats during playback.');
      return;
    }
    select(ranked[0].name);
    setMessage(span.toFixed(2) + ' s per bar. Previewing ' + label(ranked[0].name) + '.');
  }

  async function countIn() {
    stop();
    const [first, second] = twoBars();
    let ctx;
    try {
      ctx = new AudioContext();
      context.current = ctx;
      await ctx.resume();
      if (context.current !== ctx) return;
      const firstTick = ctx.currentTime + 0.06;
      for (const beat of grid.slice(first.start, second.end)) {
        const when = firstTick + (beat.time - first.time) / playbackRate;
        const tick = ctx.createOscillator();
        const gain = ctx.createGain();
        tick.frequency.value = beat.measure > 0 ? 1200 : 800;
        gain.gain.setValueAtTime(0, when);
        gain.gain.linearRampToValueAtTime(0.12, when + 0.002);
        gain.gain.exponentialRampToValueAtTime(0.0001, when + 0.06);
        tick.connect(gain).connect(ctx.destination);
        tick.start(when);
        tick.stop(when + 0.07);
        tick.onended = () => {
          if (context.current === ctx && beat === grid[second.end - 1]) stop();
        };
      }
    } catch {
      if (ctx && context.current !== ctx) return;
      stop();
      setMessage('Unable to play the count-in. Check browser audio permissions.');
    }
  }

  return (
    <>
      <div style={row}>
        <label>Preview pulse{' '}
          <select value={choice} onChange={event => select(event.target.value)} disabled={busy}
            style={{ background: '#121220', color: '#fff', border: '1px solid #ffffff26', borderRadius: 6, padding: '4px 8px' }}>
            {Object.keys(choices).map(name => <option key={name} value={name}>{label(name)}</option>)}
          </select>
        </label>
        {!locked && <button type="button" className="btn-tab" disabled={busy || !bars.length} onClick={tap}>
          {firstTap == null ? 'Tap first bar' : 'Tap next bar'}
        </button>}
        <button type="button" className="btn-tab" disabled={busy || bars.length < 2} onClick={countIn}>Two-bar count-in</button>
        {onLoop && <button type="button" className="btn-tab" disabled={busy || bars.length < 2} onClick={loopBars}>Select &amp; loop two bars</button>}
        <button type="button" className="btn-tab active" disabled={busy || (locked && !choices.restore) || change === (locked ? 'restore' : choice)} onClick={() => {
          if (locked) select('restore');
          onChange(locked ? 'restore' : choice);
        }}>
          {locked ? 'Restore original grid' : 'Lock preview'}
        </button>
        {change && <button type="button" className="btn-tab" disabled={busy} onClick={() => {
          select(locked ? 'saved' : 'original');
          onChange(null);
        }}>
          {locked ? 'Keep saved lock' : 'Unlock and restore'}
        </button>}
      </div>
      <div role="group" style={row} aria-label="Bar and tempo preview">
        {bars.slice(visibleStart, visibleStart + 5).map(bar =>
          <button key={bar.start} type="button" className="btn-tab" disabled={busy} onClick={() => {
            stop();
            setFirstTap(null);
            setMessage('');
            onSeek(bar.time);
          }}
            style={{ padding: '6px 8px', fontSize: '0.8rem', fontVariantNumeric: 'tabular-nums' }}>
            Bar {bar.measure} · {bar.time.toFixed(2)} s · {bar.bpm.toFixed(1)} BPM
          </button>)}
      </div>
      <p style={{ color: '#bdbdd5', marginTop: 8 }}>
        {reason || 'Select a bar to seek. Count-in and loop use the nearest two complete bars.'}
        {' '}Export to save this arrangement’s pulse.
      </p>
      {message && <p role="status">{message}</p>}
    </>
  );
}
