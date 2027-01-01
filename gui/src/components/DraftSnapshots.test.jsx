// @vitest-environment jsdom
import { webcrypto } from 'node:crypto';
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react';
import { afterEach, expect, it, vi } from 'vitest';
import DraftSnapshots from './DraftSnapshots';
import { snapshotScope } from '../snapshotStore';

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

function browserStore() {
  const stores = { catalog: new Map(), copies: new Map() };
  const db = {
    close() {},
    transaction() {
      const tx = {
        objectStore(name) {
          const rows = stores[name];
          return {
            add(value, id = value.id) {
              rows.set(id, structuredClone(value));
              return { result: id };
            },
            get: id => ({ result: structuredClone(rows.get(id)) }),
            delete: id => ({ result: rows.delete(id) }),
            index: field => ({
              getAll: key => ({ result: [...rows.values()].filter(row => row[field] === key) }),
            }),
          };
        },
      };
      queueMicrotask(() => tx.oncomplete?.());
      return tx;
    },
  };
  vi.stubGlobal('indexedDB', {
    open() {
      const request = { result: db };
      queueMicrotask(() => request.onsuccess());
      return request;
    },
  });
  return stores;
}

it('validates a renamed snapshot, prevents stale restores and confirms deletion', async () => {
  vi.stubGlobal('crypto', webcrypto);
  const stores = browserStore();
  const chart = {
    chart_id: 'example', filename: 'example.feedpak', source_sha256: 'a'.repeat(64),
    arrangement_id: 'bass', open_midi: [28, 33, 38, 43], capo: 0, pulse: { choices: { original: [] } },
  };
  chart.snapshotScope = await snapshotScope('', {}, chart);
  const draft = { notes: [{ id: 'n1' }], anchors: [{ time: 1 }], pulseChoice: 'original', revision: {} };
  const onRestore = vi.fn();
  const props = { apiBase: '', authHeaders: () => ({}), chart, state: draft, onRestore };
  const first = render(<DraftSnapshots {...props} />);
  fireEvent.click(await screen.findByText('Saved snapshots · 0'));
  fireEvent.change(screen.getByLabelText('Snapshot name'), { target: { value: 'Before edit' } });
  fireEvent.click(screen.getByText('Save snapshot'));
  await screen.findByText('Saved snapshots · 1');
  first.unmount();
  const renamed = { ...props, chart: { ...chart, chart_id: 'renamed' } };
  const view = render(<DraftSnapshots {...renamed} />);
  fireEvent.click(await screen.findByText('Saved snapshots · 1'));
  const id = [...stores.catalog.keys()][0];
  fireEvent.change(screen.getByLabelText('Saved snapshot'), { target: { value: id } });
  const pending = Promise.withResolvers();
  const request = vi.fn()
    .mockResolvedValueOnce(Response.json({ validated: false }))
    .mockImplementationOnce(() => pending.promise)
    .mockResolvedValueOnce(Response.json({ validated: true, note_count: 1 }));
  vi.stubGlobal('fetch', request);
  fireEvent.click(screen.getByText('Restore snapshot'));
  await screen.findByText('Snapshot validation failed.');
  expect(onRestore).not.toHaveBeenCalled();
  expect(request.mock.calls[0][0]).toBe('/api/studio/charts/renamed/validate-snapshot');
  expect(JSON.parse(request.mock.calls[0][1].body)).toMatchObject({
    arrangement_id: 'bass', notes: draft.notes, pulse_choice: 'original', source_sha256: chart.source_sha256,
  });
  fireEvent.click(screen.getByText('Restore snapshot'));
  view.rerender(<DraftSnapshots {...renamed} state={{ ...draft, revision: {} }} />);
  await act(async () => pending.resolve(Response.json({ validated: true, note_count: 1 })));
  await screen.findByText('Draft changed. Restore again to confirm.');
  expect(onRestore).not.toHaveBeenCalled();
  fireEvent.click(screen.getByText('Restore snapshot'));
  await screen.findByText(/Snapshot restored/);
  expect(onRestore).toHaveBeenCalledWith({ notes: draft.notes, anchors: draft.anchors, pulseChoice: 'original' });
  fireEvent.click(screen.getByText('Delete snapshot'));
  expect(stores.copies.size).toBe(1);
  fireEvent.click(screen.getByText('Confirm deletion'));
  await screen.findByText('Saved snapshots · 0');
  expect(stores.copies.size).toBe(0);
});
