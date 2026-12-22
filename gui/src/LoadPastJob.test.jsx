// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { afterEach, expect, it, vi } from 'vitest';
import App from './App';

vi.mock('./utils/sse', async (importOriginal) => ({
  ...await importOriginal(),
  streamJobProgress: vi.fn(async () => {}),
}));

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
  window.localStorage.clear();
  window.sessionStorage.clear();
});

async function openHistoryTab() {
  const tab = screen.getByRole('button', { name: /Inspect Run ID/i });
  fireEvent.click(tab);
  return screen.getByLabelText(/Load Prior Run or Job ID/i);
}

it('rejects malformed job IDs without firing API requests or trapping the UI', async () => {
  const fetchMock = vi.fn(async () => Response.json([]));
  vi.stubGlobal('fetch', fetchMock);
  render(<App />);

  const input = await openHistoryTab();
  fireEvent.change(input, { target: { value: 'not-a-valid-id' } });
  fireEvent.click(screen.getByRole('button', { name: /Inspect Run State/i }));

  await waitFor(() => {
    expect(screen.getByText(/Invalid job ID/i)).toBeTruthy();
  });
  expect(fetchMock.mock.calls.some(([url]) => String(url).includes('/api/jobs/not-a-valid-id'))).toBe(false);
  expect(screen.getByLabelText(/Load Prior Run or Job ID/i)).toBeTruthy();
});

it('normalizes hyphenated UUIDs to 32-char hex when loading a past job', async () => {
  const hyphenated = '05F48F61-60A4-4AE2-9235-EEB7EBD5E22E';
  const normalized = '05f48f6160a44ae29235eeb7ebd5e22e';
  const fetchMock = vi.fn(async (url) => {
    const u = String(url);
    if (u.endsWith(`/api/jobs/${normalized}`)) {
      return Response.json({ job_id: normalized, status: 'COMPLETED', workflow: 'specialist' });
    }
    if (u.endsWith(`/api/jobs/${normalized}/logs`)) {
      return Response.json({ logs: [] });
    }
    return Response.json([]);
  });
  vi.stubGlobal('fetch', fetchMock);
  render(<App />);

  const input = await openHistoryTab();
  fireEvent.change(input, { target: { value: hyphenated } });
  fireEvent.click(screen.getByRole('button', { name: /Inspect Run State/i }));

  await waitFor(() => {
    expect(fetchMock.mock.calls.some(([url]) => String(url).endsWith(`/api/jobs/${normalized}`))).toBe(true);
  });
});

it('clears jobId on HTTP 404 so the upload and history UI remains accessible', async () => {
  const missingId = 'c'.repeat(32);
  const fetchMock = vi.fn(async (url) => {
    if (String(url).endsWith(`/api/jobs/${missingId}`)) {
      return new Response('Not Found', { status: 404 });
    }
    return Response.json([]);
  });
  vi.stubGlobal('fetch', fetchMock);
  render(<App />);

  const input = await openHistoryTab();
  fireEvent.change(input, { target: { value: missingId } });
  fireEvent.click(screen.getByRole('button', { name: /Inspect Run State/i }));

  await waitFor(() => {
    expect(screen.getByText(/Job not found or unauthorized/i)).toBeTruthy();
  });
  expect(screen.getByRole('button', { name: /Inspect Run ID/i })).toBeTruthy();
});
