export function terminalEventForStatus(status) {
  return { COMPLETED: 'pipeline_complete', FAILED: 'pipeline_error', CANCELLED: 'pipeline_cancelled' }[String(status).toUpperCase()];
}

export function createSseParser({ onEvent, onId = () => {}, onRetry = () => {}, lastEventId = '' }) {
  let line = '';
  let data = [];
  let event = '';
  let id = lastEventId;
  let skipLf = false;
  let first = true;
  let dataSize = 0;

  const consumeLine = () => {
    const current = line;
    line = '';
    if (current === '') {
      onId(id);
      if (data.length) onEvent({ event: event || 'message', data: data.join('\n'), id });
      data = [];
      event = '';
      dataSize = 0;
      return;
    }
    if (current.startsWith(':')) return;
    const colon = current.indexOf(':');
    const field = colon < 0 ? current : current.slice(0, colon);
    let value = colon < 0 ? '' : current.slice(colon + 1);
    if (value.startsWith(' ')) value = value.slice(1);
    if (field === 'data') {
      data.push(value);
      dataSize += value.length + 1;
    } else if (field === 'event') event = value;
    else if (field === 'id' && !value.includes('\0')) id = value;
    else if (field === 'retry' && /^\d+$/.test(value)) {
      const delay = Number(value);
      if (Number.isSafeInteger(delay)) onRetry(delay);
    }
  };

  return {
    push(text) {
      for (const character of text) {
        if (first) {
          first = false;
          if (character === '\uFEFF') continue;
        }
        if (skipLf) {
          skipLf = false;
          if (character === '\n') continue;
        }
        if (character === '\r' || character === '\n') {
          consumeLine();
          skipLf = character === '\r';
        } else line += character;
        if (line.length + dataSize > 1024 * 1024) throw new Error('Progress event exceeds size limit');
      }
    },
  };
}

function abortableDelay(milliseconds, signal) {
  return new Promise((resolve, reject) => {
    const abort = () => {
      clearTimeout(timer);
      reject(new DOMException('Progress subscription aborted', 'AbortError'));
    };
    const timer = setTimeout(() => {
      signal?.removeEventListener('abort', abort);
      resolve();
    }, milliseconds);
    if (signal?.aborted) abort();
    else signal?.addEventListener('abort', abort, { once: true });
  });
}

function fatal(message) {
  const error = new Error(message);
  error.permanent = true;
  return error;
}

export async function streamJobProgress({
  url, snapshotUrl, headers = {}, signal, onEvent, onSnapshot,
  lastEventId = '', onId = () => {}, maxReconnects = 5,
  fetchImpl = fetch, wait = abortableDelay,
}) {
  let cursor = lastEventId;
  let retry = 1000;
  let reconnects = 0;
  let lastError;

  const reconcile = async () => {
    if (!snapshotUrl || !onSnapshot) return false;
    try {
      const response = await fetchImpl(snapshotUrl, { headers, signal, cache: 'no-store' });
      if ([401, 403, 404].includes(response.status)) throw fatal(`Job status request failed: ${response.status}`);
      if (!response.ok) return false;
      return onSnapshot(await response.json()) === true;
    } catch (error) {
      if (signal?.aborted || error.permanent) throw error;
      return false;
    }
  };

  if (await reconcile()) return;
  while (!signal?.aborted) {
    let terminal = false;
    try {
      const requestHeaders = new Headers(headers);
      requestHeaders.set('Accept', 'text/event-stream');
      if (cursor) requestHeaders.set('Last-Event-ID', cursor);
      const response = await fetchImpl(url, { headers: requestHeaders, signal, cache: 'no-store' });
      if ([204, 401, 403, 404].includes(response.status)) {
        if (response.status === 204 && await reconcile()) return;
        throw fatal(`Progress stream stopped: ${response.status}`);
      }
      if (!response.ok) throw new Error(`Progress stream failed: ${response.status}`);
      if (!response.body || !response.headers.get('content-type')?.toLowerCase().startsWith('text/event-stream')) {
        throw fatal('Progress endpoint did not return an event stream');
      }
      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      const parser = createSseParser({
        lastEventId: cursor,
        onEvent: (event) => { if (!terminal) terminal = onEvent(event) === true; },
        onId: (id) => { cursor = id; onId(id); },
        onRetry: (delay) => { retry = Math.max(100, Math.min(delay, 30000)); },
      });
      try {
        while (!terminal && !signal?.aborted) {
          const { value, done } = await reader.read();
          if (done) break;
          parser.push(decoder.decode(value, { stream: true }));
        }
      } finally {
        await reader.cancel().catch(() => {});
        reader.releaseLock();
      }
      if (terminal) return;
    } catch (error) {
      if (signal?.aborted || error.name === 'AbortError' || error.permanent) throw error;
      lastError = error;
    }
    if (await reconcile()) return;
    if (reconnects >= maxReconnects) {
      throw new Error(`Progress connection lost after ${maxReconnects} retries${lastError ? `: ${lastError.message}` : ''}`);
    }
    const delay = Math.min(retry * 2 ** reconnects, 30000);
    reconnects += 1;
    await wait(delay, signal);
  }
}
