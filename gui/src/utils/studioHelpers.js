export const STRING_SHORT = ['E2', 'A2', 'D3', 'G3', 'B3', 'e4'];
export const BASS_STRING_SHORT = ['E1', 'A1', 'D2', 'G2'];

export function stringLabel(stringIndex, openMidi) {
  const labels = Array.isArray(openMidi) && openMidi.length === 4 ? BASS_STRING_SHORT : STRING_SHORT;
  return labels[stringIndex] ?? `S${stringIndex + 1}`;
}

export async function failureMessage(response, fallback) {
  const detail = await response.json().then((data) => data.detail).catch(() => null);
  return typeof detail === 'string' ? detail : fallback;
}

export function pushUndoSnapshot(stack, snapshot, limit = 25) {
  return [...stack.slice(-(limit - 1)), snapshot];
}
