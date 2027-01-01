import { draftKey } from './draftStore';

export function snapshotScope(api, headers, chart) {
  return draftKey(api, headers, { chart_id: 'snapshot-v1', source_sha256: chart.source_sha256 }, chart.arrangement_id);
}

function transact(mode, run) {
  return new Promise((resolve, reject) => {
    const open = indexedDB.open('studio-snapshots', 1);
    open.onupgradeneeded = () => {
      const db = open.result;
      db.createObjectStore('catalog', { keyPath: 'id' }).createIndex('scope', 'scope');
      db.createObjectStore('copies');
    };
    open.onerror = () => reject(open.error);
    open.onsuccess = () => {
      const db = open.result;
      try {
        const tx = db.transaction(['catalog', 'copies'], mode);
        tx.onabort = () => reject(tx.error);
        const request = run(tx.objectStore('catalog'), tx.objectStore('copies'));
        tx.oncomplete = () => resolve(request.result);
      } catch (error) {
        reject(error);
      } finally {
        db.close();
      }
    };
  });
}

export function listSnapshots(scope) {
  return transact('readonly', catalog => catalog.index('scope').getAll(scope));
}

export function saveSnapshot(scope, name, chart, state) {
  const id = crypto.randomUUID();
  const entry = {
    id, scope, name, filename: chart.filename, created: Date.now(),
    notes: state.notes.length,
  };
  const payload = {
    version: 1, source_sha256: chart.source_sha256, arrangement_id: chart.arrangement_id,
    open_midi: chart.open_midi, capo: chart.capo, notes: state.notes, pulse_choice: state.pulseChoice,
  };
  return transact('readwrite', (catalog, copies) => {
    copies.add({ scope, payload, anchors: state.anchors }, id);
    return catalog.add(entry);
  });
}

export async function loadSnapshot(scope, id, chart) {
  const copy = await transact('readonly', (_, copies) => copies.get(id));
  const data = copy?.payload;
  if (!scope || copy?.scope !== scope || data?.version !== 1 || !Array.isArray(copy.anchors) ||
      !Array.isArray(data.notes) || copy.anchors.some(row => !Number.isFinite(row?.time)) ||
      (data.pulse_choice != null && !Array.isArray(chart.pulse?.choices?.[data.pulse_choice])) ||
      data.source_sha256 !== chart.source_sha256 || data.arrangement_id !== chart.arrangement_id ||
      data.capo !== chart.capo || JSON.stringify(data.open_midi) !== JSON.stringify(chart.open_midi)) {
    throw Error('This snapshot needs its original source, part and tuning.');
  }
  return copy;
}

export function deleteSnapshot(id) {
  return transact('readwrite', (catalog, copies) => {
    copies.delete(id);
    return catalog.delete(id);
  });
}
