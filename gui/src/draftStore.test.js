import { webcrypto } from 'node:crypto';
import { expect, test, vi, afterEach } from 'vitest';

afterEach(() => vi.unstubAllGlobals());
import { draftKey, openTabDraft, recoverDraft, saveDraft, tabDraftStatus } from './draftStore';
import { snapshotScope } from './snapshotStore';

test('draft survives reload only with the same account, part and source', async () => {
  const data = new Map();
  vi.stubGlobal('crypto', webcrypto);
  vi.stubGlobal('sessionStorage', { setItem: (k,v) => data.set(k,v), getItem: k => data.get(k), removeItem: k => data.delete(k) });
  const source = {chart_id: '1', source_sha256: 'source', notes: [], anchors: []};
  const key = await draftKey('api', {authorization: 'account-a'}, source, 'lead');
  expect(key).toBeTruthy();
  expect(key).not.toContain('account-a');
  saveDraft(key, {notes: [{fret: 8}], anchors: []});
  expect(recoverDraft(key, source).notes[0].fret).toBe(8);
  expect(await draftKey('api', {authorization:'account-b'}, source, 'lead')).not.toBe(key);
  expect(await draftKey('api', {authorization:'account-a'}, source, 'bass')).not.toBe(key);
  expect(await draftKey('api', {authorization:'account-a'}, {...source,source_sha256:'changed'}, 'lead')).not.toBe(key);
  saveDraft(key, { notes: [], anchors: [], pulseChoice: 'half' });
  expect(recoverDraft(key, source)).toBeNull();
  const withGrid = { ...source, pulse: { choices: { half: [{ time: 1, measure: 1 }] } } };
  const recovered = recoverDraft(key, withGrid);
  expect(recovered.pulseChoice).toBe('half');
  expect(recovered.undoStack[0].pulseChoice).toBeUndefined();
  const locks = [{ kind: 'part', id: 'approved', approved: [{ id: 'a' }] }];
  const editHistory = [{ reason: 'Fingering', events: [] }];
  saveDraft(key, { notes: [], anchors: [], locks, editHistory });
  const draft = recoverDraft(key, source);
  expect(draft.locks).toEqual(locks);
  expect(draft.editHistory).toEqual(editHistory);
  expect(draft.undoStack[0]).toMatchObject({ locks: [], editHistory: [] });
  saveDraft(key, null);
  expect(recoverDraft(key, source)).toBeNull();
});

function historyFixture() {
  const data = new Map();
  const storage = {
    getItem: key => data.get(key),
    setItem: (key, value) => data.set(key, value),
    removeItem: key => data.delete(key),
  };
  vi.stubGlobal('sessionStorage', storage);
  const chart = {
    notes: [{ id: 'a', t: 1, d: 2, fret: 5, string: 0 }, { id: 'b', t: 1, d: 2, fret: 0, string: 1 }],
    anchors: [{ time: 1, fret: 5 }], locks: [], pulse: { choices: { half: [] } },
  };
  const source = {
    notes: chart.notes, anchors: chart.anchors, locks: [], revision: { source: true }, editHistory: [],
  };
  const lock = { kind: 'notes', id: 'voice', note_ids: ['b'], approved: [chart.notes[1]] };
  const locked = { ...source, revision: {}, locks: [lock] };
  const after = { ...chart.notes[0], d: 1.5, bend_points: [{ t: 0.5, step: 1 }] };
  const change = { reason: 'Release', events: [{ id: 'a', before: chart.notes[0], after }] };
  const current = { ...locked, notes: [after, chart.notes[1]], editHistory: [change] };
  const pulse = { ...current, pulseChoice: 'half' };
  const unlocked = { ...pulse, locks: [] };
  return { chart, storage, source, current, draft: {
    ...current, chart, undoStack: [source, locked], redoStack: [unlocked, pulse],
  } };
}

test('restores each history step, unison identity, bends and the next redo in order', () => {
  const { chart, draft, storage } = historyFixture();
  expect(saveDraft('k', draft)).toBe('');
  const saved = storage.getItem('k');
  expect(saved.match(/"reason":"Release"/g)).toHaveLength(1);
  const restored = recoverDraft('k', chart);
  expect(restored.notes).toEqual(draft.notes);
  expect(restored.undoStack[1].notes).toBe(chart.notes);
  expect(restored.undoStack[1].locks).toEqual(draft.locks);
  expect(restored.undoStack[0].revision.source).toBe(true);
  expect(restored.redoStack).toEqual(draft.redoStack);
  expect(restored.revision).not.toBe(restored.redoStack[0].revision);
  expect(recoverDraft('k', { ...chart, pulse: null })).toBeNull();
  const corrupt = JSON.parse(saved);
  corrupt.states.at(-1).notes[0] = -1;
  storage.setItem('k', JSON.stringify(corrupt));
  expect(recoverDraft('k', chart)).toBeNull();
});

test('quota fallback keeps the current edit or the last recoverable copy and warns', () => {
  const { chart, draft, storage, source, current } = historyFixture();
  const write = storage.setItem;
  storage.setItem = (key, value) => {
    if (JSON.parse(value).version) throw Error('quota');
    write(key, value);
  };
  expect(saveDraft('k', draft)).toMatch(/Only the current draft/);
  expect(recoverDraft('k', chart)).toMatchObject(current);
  storage.setItem = () => { throw Error('full'); };
  expect(saveDraft('k', { ...draft, notes: [] })).toMatch(/Export before leaving/);
  expect(recoverDraft('k', chart).notes).toEqual(current.notes);
  expect(saveDraft('k', { ...source, chart, undoStack: [], redoStack: [current] })).toMatch(/Redo history/);
  expect(recoverDraft('k', chart)).toBeNull();
});

test('a full undo window can end on a modified revision after older steps expire', () => {
  const { chart, current } = historyFixture();
  const redoStack = Array.from({ length: 25 }, (_, i) => ({ ...current, anchors: [{ time: i }] }));
  saveDraft('k', { ...current, chart, undoStack: [], redoStack });
  const restored = recoverDraft('k', chart);
  expect(restored.revision.source).toBeFalsy();
  expect(restored.notes).toEqual(current.notes);
  expect(restored.redoStack).toEqual(redoStack);
});

test('legacy migration works on a copy and preserves unsupported or unreadable history', () => {
  const { storage, chart, current } = historyFixture();
  const raw = JSON.stringify(current);
  storage.setItem('draft', raw);
  const { draft, warning } = openTabDraft('draft', chart);
  expect(warning).toBeUndefined();
  expect(saveDraft('draft', draft)).toBe('');
  expect(JSON.parse(storage.getItem('draft')).version).toBe(2);
  expect(storage.getItem('draft.legacy')).toBe(raw);
  saveDraft('draft', null);
  expect(storage.getItem('draft.legacy')).toBeUndefined();
  for (const value of ['{', '{"version":999}']) {
    storage.setItem('draft', value);
    expect(openTabDraft('draft', chart).warning).toMatch(/paused/);
    expect(storage.getItem('draft')).toBe(value);
  }
  storage.setItem('draft', raw);
  storage.setItem = () => { throw Error('quota'); };
  const limited = openTabDraft('draft', chart);
  expect(limited.warning).toMatch(/paused/);
  expect(limited.draft.notes).toEqual(current.notes);
  expect(storage.getItem('draft')).toBe(raw);
});

test('snapshots follow identical bytes across renames and isolate credentials and part IDs', async () => {
  vi.stubGlobal('crypto', webcrypto);
  const source = { chart_id: 'old', source_sha256: 'a'.repeat(64), arrangement_id: 'lead' };
  const key = (changes = {}, token = 'private') =>
    snapshotScope('api', { authorization: token }, { ...source, ...changes });
  const original = await key();
  expect(original).not.toContain('private');
  expect(await key({ chart_id: 'new' })).toBe(original);
  expect(await key({ source_sha256: 'b'.repeat(64) })).not.toBe(original);
  expect(await key({ arrangement_id: 'other' })).not.toBe(original);
  expect(await key({}, 'second')).not.toBe(original);
});

test('library inspection distinguishes unsaved edits from redo and leaves unknown versions untouched', () => {
  const { chart, storage, source, current, draft } = historyFixture();
  expect(tabDraftStatus('part')).toBe('');
  saveDraft('part', draft);
  expect(tabDraftStatus('part')).toBe('Local draft');
  saveDraft('part', { ...source, chart, undoStack: [], redoStack: [current] });
  expect(tabDraftStatus('part')).toBe('Redo available');
  saveDraft('part', current);
  expect(tabDraftStatus('part')).toBe('Local draft');
  storage.setItem('part', '{"version":5}');
  expect(tabDraftStatus('part')).toBe('Unknown');
  expect(storage.getItem('part')).toBe('{"version":5}');
});
