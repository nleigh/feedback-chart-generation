import { useState } from 'react';

function ConversionPart({ part, format }) {
  const [offset, setOffset] = useState(0);
  const size = 20;
  const changes = part.changes;
  const dropped = changes.filter(row => row.dropped).length;
  const label = `${part.track}. ${part.name}`;
  if (!changes.length) return <p>{label} · No measured changes across {part.source_events} events.</p>;
  return (
    <details>
      <summary>{label} · {changes.length} of {part.source_events} events changed · {dropped} dropped</summary>
      <p>{part.tie_segments} tie segments read back. Positive shifts are later. String 0 is the lowest.</p>
      <div style={{ overflowX: 'auto' }}>
        <table aria-label={`${format} changes for ${label}`}>
          <thead><tr><th>Event</th><th>Source time</th><th>String / fret</th><th>Attack Δ</th><th>Release Δ</th><th>Changes</th></tr></thead>
          <tbody>{changes.slice(offset, offset + size).map(row => (
            <tr key={row.event}>
              <td>{row.event}</td><td>{row.attack_s.toFixed(3)} s</td><td>{row.string} / {row.fret}</td>
              <td>{row.dropped ? '—' : `${row.attack_shift_ms} ms`}</td>
              <td>{row.dropped ? '—' : `${row.release_shift_ms} ms`}</td>
              <td>{[
                row.dropped === 'attack_overflow' && 'Dropped overlapping attack',
                row.dropped === 'string_out_of_range' && 'Dropped unavailable string',
                row.dropped && !['string_out_of_range', 'attack_overflow'].includes(row.dropped) && 'Dropped attack',
                row.gp5_fret != null && row.fret !== row.gp5_fret && `Fret changed to ${row.gp5_fret}`,
                row.truncated && 'Shortened at reattack',
                row.ties > 0 && `${row.ties} tie segments`,
                row.omitted?.length > 0 && `Omitted ${row.omitted.join(', ')}`,
              ].filter(Boolean).join(' · ') || 'Timing'}</td>
            </tr>
          ))}</tbody>
        </table>
      </div>
      {changes.length > size && (
        <div className="pipeline-actions-bar">
          <button className="btn-secondary" type="button" disabled={!offset} onClick={() => setOffset(offset - size)}>Previous changes</button>
          <span>{offset + 1}–{Math.min(offset + size, changes.length)} of {changes.length}</span>
          <button className="btn-secondary" type="button" disabled={offset + size >= changes.length} onClick={() => setOffset(offset + size)}>Next changes</button>
        </div>
      )}
    </details>
  );
}

export default function ConversionReport({ report, format }) {
  const gp5 = format === 'GP5';
  return (
    <section aria-label={format + ' conversion'}>
      <h3>{format} conversion</h3>
      {Array.isArray(report?.parts) ? <>
        <p>
          {gp5
            ? `32nd-note grid · ${report.source_bpm} BPM exported at ${report.gp5_bpm} BPM.`
            : `16th-note grid · ${report.musicxml_bpm} BPM reference.`}
          {' '}Original FeedPak retained.
        </p>
        {report.parts.map(part => (
          <ConversionPart format={format} key={`${report.gp5_sha256 ?? report.musicxml_sha256}-${part.track}`} part={part} />
        ))}
      </> : <p>Conversion details unavailable. Timing and technique changes are unverified.</p>}
    </section>
  );
}
