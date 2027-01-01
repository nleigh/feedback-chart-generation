import { useEffect, useLayoutEffect, useRef, useState } from 'react';
import { deleteSnapshot, listSnapshots, loadSnapshot, saveSnapshot, snapshotScope } from '../snapshotStore';
import { failureMessage } from '../utils/studioHelpers';

export default function DraftSnapshots({ chart, state, apiBase, authHeaders, busy, onRestore }) {
  const scope = chart.snapshotScope;
  const [entries, setEntries] = useState(null);
  const [name, setName] = useState('');
  const [choice, setChoice] = useState('');
  const [pending, setPending] = useState(false);
  const [message, setMessage] = useState('');
  const [error, setError] = useState('');
  const [removing, setRemoving] = useState(false);
  const selected = entries?.find(item => item.id === choice);
  const epoch = useRef(0);

  useLayoutEffect(() => () => { epoch.current++; }, [state.revision, busy]);

  useEffect(() => {
    if (!scope) return;
    let cancelled = false;
    listSnapshots(scope).then(items => {
      if (!cancelled) setEntries(items);
    }).catch(() => {
      if (!cancelled) setError('Browser storage is unavailable. Export before leaving.');
    });
    return () => { cancelled = true; };
  }, [scope]);

  async function perform(action) {
    const generation = epoch.current;
    const checkAccount = async () => {
      const headers = authHeaders();
      if (await snapshotScope(apiBase, headers, chart) !== scope) {
        throw Error('Credentials changed. Reopen the chart before using saved snapshots.');
      }
      return headers;
    };
    setPending(true);
    setMessage('');
    setError('');
    setRemoving(false);
    try {
      const headers = await checkAccount();
      if (action === 'restore') {
        const { payload, anchors } = await loadSnapshot(scope, choice, chart);
        const response = await fetch(apiBase + '/api/studio/charts/' + encodeURIComponent(chart.chart_id) + '/validate-snapshot', {
          method: 'POST', headers: { 'Content-Type': 'application/json', ...headers },
          body: JSON.stringify(payload),
        });
        if (!response.ok) throw Error(await failureMessage(response, 'Snapshot validation failed. Reopen the source.'));
        const result = await response.json();
        if (result.validated !== true || result.note_count !== payload.notes.length) throw Error('Snapshot validation failed.');
        await checkAccount();
        if (generation !== epoch.current) throw Error('Draft changed. Restore again to confirm.');
        onRestore({ notes: payload.notes, anchors, pulseChoice: payload.pulse_choice });
        setMessage('Snapshot restored. Undo returns to the previous draft.');
      } else {
        if (action === 'save') {
          const id = await saveSnapshot(scope, name.trim(), chart, state);
          setChoice(id);
          setName('');
          setMessage('Snapshot saved in this browser.');
        } else {
          await deleteSnapshot(choice);
          setChoice('');
          setMessage('Snapshot deleted. The open draft is unchanged.');
        }
        setEntries(await listSnapshots(scope));
      }
    } catch (err) {
      setError(err.message || 'Could not access this snapshot.');
    } finally {
      setPending(false);
    }
  }

  if (!scope) return null;
  return (
    <details>
      <summary>Saved snapshots · {entries?.length ?? (error ? 'Unavailable' : 'Loading…')}</summary>
      <p>Saved in this browser profile until deleted or site data is cleared. Restore checks the draft against the same package and part on the Studio server.</p>
      <fieldset disabled={busy || pending || !entries} style={{ display: 'flex', gap: 8, flexWrap: 'wrap', border: 0 }}>
        <input aria-label="Snapshot name" placeholder="Snapshot name" maxLength={80} value={name} onChange={e => setName(e.target.value)} />
        <button type="button" className="btn-tab" disabled={!name.trim()} onClick={() => perform('save')}>Save snapshot</button>
        <select aria-label="Saved snapshot" style={{ maxWidth: '100%' }} value={choice}
          onChange={e => { setChoice(e.target.value); setRemoving(false); setError(''); setMessage(''); }}>
          <option value="">Choose a snapshot</option>
          {entries?.map(item => <option key={item.id} value={item.id}>
            {item.name} · {new Date(item.created).toLocaleString()} · {item.id.slice(0, 8)}
          </option>)}
        </select>
        {selected && <>
          <span>{selected.filename} · {chart.arrangement_id} · {selected.notes} notes</span>
          <button type="button" className="btn-tab" onClick={() => perform('restore')}>Restore snapshot</button>
          <button type="button" className="btn-tab" onClick={() => removing ? perform('delete') : setRemoving(true)}>
            {removing ? 'Confirm deletion' : 'Delete snapshot'}
          </button>
          {removing && <button type="button" className="btn-tab" onClick={() => setRemoving(false)}>Cancel</button>}
        </>}
      </fieldset>
      {message && <div role="status">{message}</div>}
      {error && <div role="alert">{error}</div>}
    </details>
  );
}
