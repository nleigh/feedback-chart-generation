// @vitest-environment jsdom
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react';
import { afterEach, expect, it, vi } from 'vitest';
import RepeatVoicing from './RepeatVoicing';

afterEach(cleanup);

const occurrence = {
  start: 6, id: 'one', section: 'verse', shift: 0, drift_ms: 12,
  edits: [{ id: 'n', time: 6, pitch: 'G3', before: [2, 5], after: [3, 0] }],
  preserved: [{ time: 7, pitches: ['A3'], reason: 'Pitch variation' }],
};
const summary = {
  preview: 'revision-token', section: 'verse', start: 1, end: 2,
  candidates: [occurrence, { ...occurrence, start: 10, id: 'two', blocked: 'Contains an approved note' }],
};

it('shows differences, skips approvals and submits only the chosen occurrence', async () => {
  const runEdit = vi.fn().mockResolvedValue(summary);
  const onSeek = vi.fn();
  const props = { revision: {}, selection: new Set(), region: { start: 1, end: 3 }, runEdit, onSeek };
  const { rerender } = render(<RepeatVoicing {...props} />);
  fireEvent.click(screen.getByText('Pin and compare repeats'));
  const [first, second] = await screen.findAllByRole('checkbox');
  expect(second.disabled).toBe(true);
  expect(screen.getByText(/G3 · string 3, fret 5 → string 4, fret 0/)).toBeTruthy();
  expect(screen.getAllByText(/Pitch variation · keep A3/)).toHaveLength(2);
  fireEvent.click(screen.getAllByText('Seek')[0]);
  expect(onSeek).toHaveBeenCalledWith(6);
  fireEvent.click(first);
  fireEvent.click(screen.getByText('Apply to selected repeats (1)'));
  expect(runEdit).toHaveBeenLastCalledWith('repeat_voicing', { repeat_ids: ['one'], repeat_preview: 'revision-token' });
  rerender(<RepeatVoicing {...props} revision={{}} />);
  expect(screen.queryByRole('checkbox')).toBeNull();
});

it('ignores a preview returned after the selection changes', async () => {
  const pending = Promise.withResolvers();
  const props = { revision: {}, selection: new Set(['one']), runEdit: () => pending.promise };
  const { rerender } = render(<RepeatVoicing {...props} />);
  fireEvent.click(screen.getByText('Pin and compare repeats'));
  rerender(<RepeatVoicing {...props} selection={new Set(['two'])} />);
  await act(async () => pending.resolve(summary));
  expect(screen.queryByRole('checkbox')).toBeNull();
});
