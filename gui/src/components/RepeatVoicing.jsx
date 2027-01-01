import { useState } from 'react';

function position([string, fret]) {
  return 'string ' + (string + 1) + ', fret ' + fret;
}

export default function RepeatVoicing({ revision, region, selection, disabled, runEdit, onSeek }) {
  const [result, setResult] = useState(null);
  const [chosen, setChosen] = useState([]);
  const preview = result?.revision === revision && result.selection === selection &&
    result.region === region ? result.summary : null;

  async function pin() {
    setResult(null);
    setChosen([]);
    const summary = await runEdit('repeat_voicing');
    if (summary) setResult({ summary, revision, region, selection });
  }

  return (
    <section aria-label="Repeat voicings" style={{ display: 'grid', gap: 8 }}>
      <strong>Repeat voicings</strong>
      <small>Select 3–64 consecutive attacks. Copy the string choices while keeping each repeat’s pitches and timing.</small>
      <button type="button" className="btn-tab" disabled={disabled} onClick={pin}>Pin and compare repeats</button>
      {preview && <>
        <div>Pinned {preview.section} · {preview.start.toFixed(3)}–{preview.end.toFixed(3)} s · {preview.candidates.length} matches</div>
        <div style={{ maxHeight: 275, overflowY: 'auto' }}>
          {preview.candidates.map(item => (
            <div key={item.id} style={{ paddingBlock: 8, borderTop: '1px solid #ffffff30' }}>
              <label>
                <input type="checkbox" disabled={disabled || Boolean(item.blocked)} checked={chosen.includes(item.id)}
                  onChange={e => setChosen(e.target.checked ? [...chosen, item.id] : chosen.filter(id => id !== item.id))} />
                {item.section} · {item.start.toFixed(3)} s · {item.shift > 0 ? '+' : ''}{item.shift} semitones
              </label>
              <button className="btn-tab" type="button" disabled={disabled} onClick={() => onSeek(item.start)}>Seek</button>
              <div>Largest timing difference {item.drift_ms} ms · {item.blocked || item.edits.length + ' changes'}</div>
              {item.preserved.map(event => (
                <div key={event.time}>{event.time} s · {event.reason} · keep {event.pitches.join(' + ')}</div>
              ))}
              {!item.blocked && item.edits.map(edit => (
                <div key={edit.id}>{edit.time} s · {edit.pitch} · {position(edit.before)} → {position(edit.after)}</div>
              ))}
            </div>
          ))}
        </div>
        <button type="button" className="btn-tab active" disabled={disabled || !chosen.length}
          onClick={() => runEdit('repeat_voicing', { repeat_ids: chosen, repeat_preview: preview.preview })}>
          Apply to selected repeats ({chosen.length})
        </button>
      </>}
    </section>
  );
}
