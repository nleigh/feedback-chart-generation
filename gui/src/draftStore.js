export async function draftKey(api, headers, chart, arrangement) {
  if (!chart.source_sha256 || !globalThis.crypto?.subtle) return null;
  const context = [api, Object.entries(headers || {}).sort(), chart.chart_id, chart.source_sha256, arrangement];
  const bytes = new TextEncoder().encode(JSON.stringify(context));
  const digest = await crypto.subtle.digest('SHA-256', bytes);
  return 'studio.draft.' + [...new Uint8Array(digest)].map(n => n.toString(16).padStart(2, '0')).join('');
}

export function saveDraft(key, draft) {
  if (!key) return;
  try {
    if (!draft) sessionStorage.removeItem(key);
    else sessionStorage.setItem(key, JSON.stringify({notes: draft.notes, anchors: draft.anchors}));
  } catch {
    try { sessionStorage.removeItem(key); } catch { return; }
  }
}

export function recoverDraft(key, chart) {
  if (!key) return null;
  try {
    const saved = JSON.parse(sessionStorage.getItem(key));
    if (!Array.isArray(saved?.notes) || !Array.isArray(saved?.anchors)) return null;
    return {chart, ...saved, undoStack: [{notes: chart.notes, anchors: chart.anchors}], redoStack: []};
  } catch {
    return null;
  }
}
