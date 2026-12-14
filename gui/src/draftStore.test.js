import { webcrypto } from 'node:crypto';
import { expect, test, vi, afterEach } from 'vitest';

afterEach(() => vi.unstubAllGlobals());
import { draftKey, recoverDraft, saveDraft } from './draftStore';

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
  saveDraft(key, null);
  expect(recoverDraft(key, source)).toBeNull();
});
