// @vitest-environment jsdom
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { afterEach, expect, it, vi } from 'vitest';
import App from './App';
import { streamJobProgress } from './utils/sse';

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

it('reopens the original submission after an outage without repeating the upload', async () => {
  const submission = 'b'.repeat(32);
  const job = 'e'.repeat(32);
  sessionStorage.setItem('studio:submission:', submission);
  let online = false;
  const request = vi.fn(async url => {
    if (url.endsWith('/submissions/' + submission)) {
      return online ? Response.json({ job_id: job }) : new Response(null, { status: 403 });
    }
    if (url.endsWith('/jobs/' + job)) {
      return Response.json({ job_id: job, status: 'COMPLETED', workflow: 'specialist' });
    }
    return Response.json([]);
  });
  vi.stubGlobal('fetch', request);
  render(<App />);
  const retry = await screen.findByRole('button', { name: 'Reconnect to submission' });
  expect(sessionStorage.getItem('studio:submission:')).toBe(submission);
  online = true;
  fireEvent.click(retry);
  await screen.findByText('Chart generated.');
  expect(sessionStorage.getItem('studio:submission:')).toBeNull();
  expect(request.mock.calls.every(([, options]) => !options?.method && !options?.body)).toBe(true);
});

it('resumes progress at the last event and rejects unrelated job snapshots', async () => {
  const job = 'a'.repeat(32);
  sessionStorage.setItem('studio:submission:', 'b'.repeat(32));
  vi.stubGlobal('fetch', vi.fn(async url => {
    if (url.includes('/submissions/')) return Response.json({ job_id: job });
    if (url.endsWith('/jobs/' + job)) return Response.json({ job_id: job, status: 'PROCESSING' });
    return Response.json([]);
  }));
  const resume = vi.fn(async ({ onSnapshot }) => {
    if (onSnapshot({ job_id: 'f'.repeat(32), status: 'FAILED' })) throw Error('Wrong job');
    onSnapshot({ job_id: job, status: 'COMPLETED' });
  });
  streamJobProgress.mockImplementationOnce(async ({ onId }) => {
    onId('17');
    throw Error('Connection lost');
  }).mockImplementationOnce(resume);
  render(<App />);
  fireEvent.click(await screen.findByRole('button', { name: 'Reconnect to job' }));
  await screen.findByText('Chart generated.');
  expect(resume).toHaveBeenCalledWith(expect.objectContaining({ lastEventId: '17' }));
});

it('cancels an in-flight submission and ignores an acceptance that arrives late', async () => {
  const acceptance = Promise.withResolvers();
  const request = vi.fn(async url => {
    if (url.endsWith('/process')) return acceptance.promise;
    if (url.endsWith('/cancel')) return Response.json({ status: 'CANCELLED' });
    return Response.json([]);
  });
  vi.stubGlobal('fetch', request);
  render(<App />);
  const file = new File(['fixture'], 'fixture.wav', { type: 'audio/wav' });
  fireEvent.change(document.querySelector('input[type=file]'), { target: { files: [file] } });
  fireEvent.change(screen.getByLabelText('QA and arrangement review'), { target: { value: 'none' } });
  fireEvent.click(screen.getByRole('button', { name: /Launch Pipeline/ }));
  const id = sessionStorage.getItem('studio:submission:');
  expect(id).toMatch(/^[a-f0-9]{32}$/);
  fireEvent.click(await screen.findByRole('button', { name: /Cancel Job/ }));
  await screen.findByRole('button', { name: /Launch Pipeline/ });
  expect(sessionStorage.getItem('studio:submission:')).toBeNull();
  expect(request).toHaveBeenCalledWith('/api/submissions/' + id + '/cancel', expect.objectContaining({ method: 'POST' }));
  await act(async () => acceptance.resolve(Response.json({ job_id: 'a'.repeat(32) })));
  expect(screen.getByRole('button', { name: /Launch Pipeline/ })).toBeTruthy();
});
