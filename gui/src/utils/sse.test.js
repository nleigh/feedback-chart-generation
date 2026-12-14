import { describe, it, expect, vi } from 'vitest';
import fixture from './fixtures/sse-starlette.json';
import { createSseParser, streamJobProgress, terminalEventForStatus } from './sse';

const response = (wire) => new Response(wire, { headers: { 'Content-Type': 'text/event-stream; charset=utf-8' } });

describe('SSE framing', () => {
  it('parses actual server-encoded CRLF bytes at every split boundary', () => {
    const bytes = new TextEncoder().encode(fixture.wire);
    for (let split = 0; split <= bytes.length; split += 1) {
      const events = [];
      const retries = [];
      const decoder = new TextDecoder();
      const parser = createSseParser({ onEvent: (event) => events.push(event), onRetry: (retry) => retries.push(retry) });
      parser.push(decoder.decode(bytes.slice(0, split), { stream: true }));
      parser.push(decoder.decode(bytes.slice(split), { stream: true }));
      expect(events).toEqual([fixture.expected]);
      expect(retries).toEqual([5000]);
    }
  });

  it.each(['\n', '\r\n', '\r'])('handles %j lines and byte-sized input', (separator) => {
    const events = [];
    const parser = createSseParser({ onEvent: (event) => events.push(event) });
    const wire = ['\uFEFF: comment', 'id: first', 'data: one', 'data:  two', '', 'id:', 'data', '', 'data: incomplete'].join(separator);
    for (const character of wire) parser.push(character);
    expect(events).toEqual([
      { event: 'message', data: 'one\n two', id: 'first' },
      { event: 'message', data: '', id: '' },
    ]);
  });

  it('ignores invalid IDs/retry fields and preserves the prior ID', () => {
    const events = [];
    const retries = [];
    const parser = createSseParser({ lastEventId: 'kept', onEvent: (event) => events.push(event), onRetry: (retry) => retries.push(retry) });
    parser.push('id: bad\0id\nretry: -1\nretry: 1.5\nretry: 9999999999999999999\nunknown: ignored\nevent:\ndata: ok\n\n');
    expect(events).toEqual([{ event: 'message', data: 'ok', id: 'kept' }]);
    expect(retries).toEqual([]);
  });

  it('bounds unfinished event data', () => {
    const parser = createSseParser({ onEvent: () => {} });
    expect(() => parser.push(`data: ${'x'.repeat(1024 * 1024 + 1)}`)).toThrow('size limit');
  });
});

describe('progress recovery', () => {
  it.each([['COMPLETED', 'pipeline_complete'], ['FAILED', 'pipeline_error'], ['CANCELLED', 'pipeline_cancelled']])('maps durable %s snapshots', (status, event) => {
    expect(terminalEventForStatus(status)).toBe(event);
    expect(terminalEventForStatus(status.toLowerCase())).toBe(event);
  });

  it('reconnects with authorization, Last-Event-ID and the server retry delay', async () => {
    const events = [];
    const fetchImpl = vi.fn()
      .mockResolvedValueOnce(response('id: 7\r\nretry: 2500\r\nevent: heartbeat\r\ndata: {}\r\n\r\n'))
      .mockResolvedValueOnce(response('id: 8\r\nevent: pipeline_complete\r\ndata: {}\r\n\r\n'));
    const wait = vi.fn().mockResolvedValue();
    await streamJobProgress({ url: '/progress', headers: { Authorization: 'Bearer fixture' }, fetchImpl, wait, onEvent: (event) => { events.push(event); return event.event === 'pipeline_complete'; } });
    expect(events.map((event) => event.id)).toEqual(['7', '8']);
    const headers = fetchImpl.mock.calls[1][1].headers;
    expect(headers.get('Authorization')).toBe('Bearer fixture');
    expect(headers.get('Last-Event-ID')).toBe('7');
    expect(wait).toHaveBeenCalledWith(2500, undefined);
  });

  it.each(['completed', 'failed', 'cancelled'])('recovers a lost terminal event from a %s snapshot', async (status) => {
    const fetchImpl = vi.fn()
      .mockResolvedValueOnce(Response.json({ status: 'processing' }))
      .mockResolvedValueOnce(response('id: 1\ndata: {}\n\n'))
      .mockResolvedValueOnce(Response.json({ status }));
    const snapshots = [];
    const wait = vi.fn();
    await streamJobProgress({ url: '/progress', snapshotUrl: '/job', fetchImpl, wait, onEvent: () => {}, onSnapshot: (snapshot) => { snapshots.push(snapshot.status); return snapshot.status !== 'processing'; } });
    expect(snapshots).toEqual(['processing', status]);
    expect(wait).not.toHaveBeenCalled();
  });

  it('does not connect to the stream when the initial snapshot is terminal', async () => {
    const fetchImpl = vi.fn().mockResolvedValue(Response.json({ status: 'completed' }));
    await streamJobProgress({ url: '/progress', snapshotUrl: '/job', fetchImpl, onEvent: () => {}, onSnapshot: () => true });
    expect(fetchImpl).toHaveBeenCalledTimes(1);
  });

  it('limits retries after repeated disconnects', async () => {
    const fetchImpl = vi.fn().mockImplementation(() => Promise.resolve(response('')));
    const wait = vi.fn().mockResolvedValue();
    await expect(streamJobProgress({ url: '/progress', fetchImpl, wait, maxReconnects: 2, onEvent: () => {} })).rejects.toThrow('after 2 retries');
    expect(fetchImpl).toHaveBeenCalledTimes(3);
    expect(wait.mock.calls.map(([delay]) => delay)).toEqual([1000, 2000]);
  });

  it.each([401, 403, 404])('does not retry permanent HTTP %i failures', async (status) => {
    const fetchImpl = vi.fn().mockResolvedValue(new Response('', { status }));
    const wait = vi.fn();
    await expect(streamJobProgress({ url: '/progress', fetchImpl, wait, onEvent: () => {} })).rejects.toThrow(String(status));
    expect(fetchImpl).toHaveBeenCalledTimes(1);
    expect(wait).not.toHaveBeenCalled();
  });

  it('aborts retry delays without creating another subscription', async () => {
    const controller = new AbortController();
    const fetchImpl = vi.fn().mockImplementation(() => Promise.resolve(response('')));
    const pending = streamJobProgress({ url: '/progress', fetchImpl, signal: controller.signal, onEvent: () => {} });
    const rejected = expect(pending).rejects.toMatchObject({ name: 'AbortError' });
    await vi.waitFor(() => expect(fetchImpl).toHaveBeenCalledTimes(1));
    controller.abort();
    await rejected;
    expect(fetchImpl).toHaveBeenCalledTimes(1);
  });
});
