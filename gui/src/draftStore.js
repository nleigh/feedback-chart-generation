export async function draftKey(api, headers, chart, arrangement) {
  if (!chart.source_sha256 || !globalThis.crypto?.subtle) return null;
  const context = [api, Object.entries(headers || {}).sort(), chart.chart_id, chart.source_sha256, arrangement];
  const bytes = new TextEncoder().encode(JSON.stringify(context));
  const digest = await crypto.subtle.digest('SHA-256', bytes);
  return 'studio.draft.' + [...new Uint8Array(digest)].map(n => n.toString(16).padStart(2, '0')).join('');
}

const fields = ['notes', 'anchors', 'locks', 'editHistory'];

export function tabDraftStatus(key) {
  if (!key) return 'Unknown';
  try {
    const raw = sessionStorage.getItem(key);
    if (raw == null) return '';
    const data = JSON.parse(raw);
    if (data.version === undefined && Array.isArray(data.notes)) return 'Local draft';
    if (data.version !== 2 || !Number.isInteger(data.cursor) || !Array.isArray(data.states) ||
        data.cursor < 0 || data.cursor >= data.states.length) return 'Unknown';
    return data.states[data.cursor] === null ? 'Redo available' : 'Local draft';
  } catch {
    return 'Unknown';
  }
}

function serializeHistory(draft) {
  const rows = [];
  const indices = new Map();
  const references = new WeakMap();
  function index(value) {
    if (references.has(value)) return references.get(value);
    const key = JSON.stringify(value);
    if (!indices.has(key)) {
      indices.set(key, rows.length);
      rows.push(value);
    }
    const id = indices.get(key);
    references.set(value, id);
    return id;
  }
  function encode(state) {
    if (state.revision?.source) return null;
    const snapshot = { pulseChoice: state.pulseChoice };
    for (const field of fields) {
      snapshot[field] = state[field] === draft.chart?.[field] ? null : state[field].map(index);
    }
    return snapshot;
  }
  const states = [...draft.undoStack, draft, ...draft.redoStack.slice().reverse()];
  return JSON.stringify({ version: 2, cursor: draft.undoStack.length, states: states.map(encode), rows });
}

export function saveDraft(key, draft) {
  const warning = 'Tab recovery could not be updated. Export before leaving or reloading.';
  if (!key) return draft ? warning : '';
  try {
    if (!draft) {
      sessionStorage.removeItem(key);
      sessionStorage.removeItem(key + '.legacy');
      return '';
    }
    if (draft.undoStack && draft.redoStack) {
      try {
        sessionStorage.setItem(key, serializeHistory(draft));
        return '';
      } catch {
        if (draft.revision?.source) {
          sessionStorage.removeItem(key);
          return 'Redo history could not be saved. Reloading will restore the original chart.';
        }
      }
    }
    const { notes, anchors, pulseChoice, locks, editHistory } = draft;
    sessionStorage.setItem(key, JSON.stringify({ notes, anchors, pulseChoice, locks, editHistory }));
    return draft.undoStack ? 'Only the current draft fits in tab storage. Reloading will lose undo and redo history.' : '';
  } catch {
    return draft ? warning : 'Tab storage is unavailable. An older draft may return after reload.';
  }
}

export function openTabDraft(key, chart) {
  if (!key) return {};
  const warning = 'Tab recovery is paused. The previous copy is untouched. Export before leaving.';
  let draft;
  try {
    const raw = sessionStorage.getItem(key);
    if (raw == null) return {};
    draft = recoverDraft(key, chart);
    if (!draft) return { warning };
    if (JSON.parse(raw).version === undefined && sessionStorage.getItem(key + '.legacy') == null) {
      sessionStorage.setItem(key + '.legacy', raw);
    }
    return { draft };
  } catch {
    return { draft, warning };
  }
}

function valid(state, chart) {
  return fields.every(field => Array.isArray(state[field]) &&
    state[field].every(row => row && typeof row === 'object' && !Array.isArray(row))) &&
    (state.pulseChoice == null || Array.isArray(chart.pulse?.choices?.[state.pulseChoice])) &&
    state.locks.every(lock => lock.id && lock.kind) &&
    state.editHistory.every(change => Array.isArray(change.events));
}

export function recoverDraft(key, chart) {
  if (!key) return null;
  try {
    const saved = JSON.parse(sessionStorage.getItem(key));
    if (!saved) return null;
    const source = { notes: chart.notes, anchors: chart.anchors, locks: chart.locks ?? [], editHistory: [], revision: { source: true } };
    if (saved.version === undefined) {
      const state = { notes: saved.notes, anchors: saved.anchors, pulseChoice: saved.pulseChoice,
        locks: saved.locks ?? source.locks, editHistory: saved.editHistory ?? [] };
      return valid(state, chart) ? { chart, ...state, revision: {}, undoStack: [source], redoStack: [] } : null;
    }
    const { version, states, cursor, rows } = saved;
    if (version !== 2 || !Array.isArray(states) || !Array.isArray(rows) ||
      states.length > 26 || !Number.isInteger(cursor) || cursor < 0 || cursor >= states.length) return null;
    const history = states.map((snapshot, i) => {
      if (snapshot === null && i === 0) return source;
      const state = { pulseChoice: snapshot.pulseChoice, revision: {} };
      for (const field of fields) {
        state[field] = snapshot[field] === null ? chart[field] :
          snapshot[field].map(id => Number.isInteger(id) ? rows[id] : null);
      }
      if (!valid(state, chart)) throw Error('Invalid Studio history');
      return state;
    });
    return {
      chart, ...history[cursor], undoStack: history.slice(0, cursor), redoStack: history.slice(cursor + 1).reverse(),
    };
  } catch {
    return null;
  }
}
