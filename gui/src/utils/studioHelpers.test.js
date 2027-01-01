import { describe, expect, it } from 'vitest';
import { failureMessage, pushUndoSnapshot, stringLabel } from './studioHelpers';

describe('studioHelpers', () => {
  it('formats 6-string guitar and 4-string bass labels cleanly', () => {
    expect(stringLabel(0, [40, 45, 50, 55, 59, 64])).toBe('E2');
    expect(stringLabel(5, [40, 45, 50, 55, 59, 64])).toBe('e4');
    expect(stringLabel(0, [28, 33, 38, 43])).toBe('E1');
    expect(stringLabel(3, [28, 33, 38, 43])).toBe('G2');
  });

  it('extracts string detail from JSON error responses and falls back otherwise', async () => {
    const okDetail = new Response(JSON.stringify({ detail: 'Locked phrase' }), { status: 400 });
    expect(await failureMessage(okDetail, 'fallback')).toBe('Locked phrase');

    const badJson = new Response('not-json', { status: 500 });
    expect(await failureMessage(badJson, 'fallback')).toBe('fallback');
  });

  it('bounds undo stack size to the configured limit', () => {
    const stack = Array.from({ length: 25 }, (_, idx) => idx);
    const next = pushUndoSnapshot(stack, 99, 25);
    expect(next).toHaveLength(25);
    expect(next[0]).toBe(1);
    expect(next[24]).toBe(99);
  });
});
