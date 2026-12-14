import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import {
  isNotifyEnabled,
  setNotifyEnabled,
  playChime,
  browserNotify,
  enableBrowserNotifications,
  notifyCompletion,
} from './notify.js';

function makeLocalStorage() {
  const store = new Map();
  return {
    getItem: (key) => (store.has(key) ? store.get(key) : null),
    setItem: (key, value) => {
      store.set(key, String(value));
    },
    clear: () => store.clear(),
  };
}

describe('notify utility', () => {
  beforeEach(() => {
    vi.stubGlobal('window', { localStorage: makeLocalStorage() });
    vi.stubGlobal('Notification', undefined);
    vi.stubGlobal('AudioContext', undefined);
    vi.stubGlobal('webkitAudioContext', undefined);
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('defaults to enabled when no preference is stored', () => {
    expect(isNotifyEnabled()).toBe(true);
  });

  it('toggles the stored preference', () => {
    setNotifyEnabled(false);
    expect(isNotifyEnabled()).toBe(false);
    setNotifyEnabled(true);
    expect(isNotifyEnabled()).toBe(true);
  });

  it('playChime is a no-op without an AudioContext constructor', () => {
    expect(() => playChime('success')).not.toThrow();
    expect(() => playChime('error')).not.toThrow();
  });

  it('browserNotify is a no-op when the Notification API is missing', () => {
    expect(() => browserNotify('title', 'body')).not.toThrow();
  });

  it('browserNotify is a no-op when permission is not granted', () => {
    const NotificationStub = vi.fn();
    NotificationStub.permission = 'default';
    vi.stubGlobal('Notification', NotificationStub);
    browserNotify('title', 'body');
    expect(NotificationStub).not.toHaveBeenCalled();
  });

  it('browserNotify posts when permission is granted', () => {
    const NotificationStub = vi.fn();
    NotificationStub.permission = 'granted';
    vi.stubGlobal('Notification', NotificationStub);
    browserNotify('Chart ready', 'song completed');
    expect(NotificationStub).toHaveBeenCalledWith('Chart ready', {
      body: 'song completed',
    });
  });

  it('enableBrowserNotifications reports unsupported without the API', async () => {
    await expect(enableBrowserNotifications()).resolves.toBe('unsupported');
  });

  it('enableBrowserNotifications requests permission when default', async () => {
    const NotificationStub = vi.fn();
    NotificationStub.permission = 'default';
    NotificationStub.requestPermission = vi.fn().mockResolvedValue('granted');
    vi.stubGlobal('Notification', NotificationStub);
    await expect(enableBrowserNotifications()).resolves.toBe('granted');
    expect(NotificationStub.requestPermission).toHaveBeenCalled();
  });

  it('notifyCompletion skips everything when disabled', () => {
    setNotifyEnabled(false);
    expect(() => notifyCompletion('success', 'song.wav')).not.toThrow();
  });

  it('notifyCompletion posts a notification when enabled and granted', () => {
    const NotificationStub = vi.fn();
    NotificationStub.permission = 'granted';
    vi.stubGlobal('Notification', NotificationStub);
    notifyCompletion('success', 'song.wav');
    expect(NotificationStub).toHaveBeenCalledWith('Chart ready', {
      body: 'song.wav completed',
    });
    notifyCompletion('error', 'song.wav');
    expect(NotificationStub).toHaveBeenCalledWith('Chart job failed', {
      body: 'song.wav failed',
    });
  });
});
