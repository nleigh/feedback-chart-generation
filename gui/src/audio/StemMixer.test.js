import { describe, it, expect, vi, beforeEach } from 'vitest';
import StemMixer from './StemMixer.js';

describe('StemMixer Module', () => {
  let mockAudioContext;
  let mixer;

  beforeEach(() => {
    mockAudioContext = {
      currentTime: 0,
      state: 'running',
      destination: {},
      createGain: vi.fn().mockImplementation(() => ({
        gain: { value: 1.0 },
        connect: vi.fn(),
      })),
      createBufferSource: vi.fn().mockImplementation(() => ({
        buffer: null,
        connect: vi.fn(),
        start: vi.fn(),
        stop: vi.fn(),
      })),
      decodeAudioData: vi.fn().mockResolvedValue({
        duration: 120,
        numberOfChannels: 2,
        sampleRate: 44100,
      }),
      resume: vi.fn().mockResolvedValue(),
      close: vi.fn().mockResolvedValue(),
    };

    mixer = new StemMixer(mockAudioContext);
  });

  it('initializes StemMixer with given AudioContext', () => {
    expect(mixer.audioContext).toBe(mockAudioContext);
    expect(mixer.isPlaying).toBe(false);
    expect(mixer.stems.size).toBe(0);
  });

  it('adds stem buffer manually and sets initial volume', () => {
    const dummyBuffer = { duration: 60 };
    mixer.addStemBuffer('guitar', dummyBuffer);

    expect(mixer.stems.has('guitar')).toBe(true);
    const stem = mixer.stems.get('guitar');
    expect(stem.buffer).toBe(dummyBuffer);
    expect(stem.volume).toBe(1.0);
    expect(stem.gainNode.gain.value).toBe(1.0);
  });

  it('synchronously starts stem playback when play() is invoked', async () => {
    mixer.addStemBuffer('guitar', { duration: 60 });
    mixer.addStemBuffer('backing', { duration: 60 });

    await mixer.play(5.0);

    expect(mixer.isPlaying).toBe(true);
    expect(mockAudioContext.createBufferSource).toHaveBeenCalledTimes(2);
    expect(mixer.pauseOffset).toBe(5.0);
  });

  it('seeks to target offset and resumes playback asynchronously', async () => {
    mixer.addStemBuffer('guitar', { duration: 60 });
    await mixer.play(0);

    await mixer.seek(25.0);

    expect(mixer.isPlaying).toBe(true);
    expect(mixer.pauseOffset).toBe(25.0);
  });

  it('throws descriptive error on loadStems HTTP failure', async () => {
    globalThis.fetch = vi.fn().mockResolvedValue({
      ok: false,
      status: 404,
    });

    await expect(
      mixer.loadStems({ guitar: '/stems/guitar.ogg' })
    ).rejects.toThrow("Failed to load stem 'guitar' from /stems/guitar.ogg: HTTP status 404");
  });

  it('pauses and stores current timestamp offset', async () => {
    mixer.addStemBuffer('guitar', { duration: 60 });
    await mixer.play(0);
    mockAudioContext.currentTime = 12.5;

    mixer.pause();

    expect(mixer.isPlaying).toBe(false);
    expect(mixer.getCurrentTime()).toBe(12.5);
  });

  it('stops playback and resets offset to zero', async () => {
    mixer.addStemBuffer('guitar', { duration: 60 });
    await mixer.play(0);
    mockAudioContext.currentTime = 10.0;

    mixer.stop();

    expect(mixer.isPlaying).toBe(false);
    expect(mixer.getCurrentTime()).toBe(0);
  });

  it('handles volume, mute, and solo controls accurately without drift', () => {
    mixer.addStemBuffer('guitar', { duration: 60 });
    mixer.addStemBuffer('backing', { duration: 60 });
    mixer.addStemBuffer('vocals', { duration: 60 });

    // Set volume
    mixer.setVolume('guitar', 0.8);
    expect(mixer.stems.get('guitar').gainNode.gain.value).toBe(0.8);

    // Mute backing
    mixer.setMute('backing', true);
    expect(mixer.stems.get('backing').gainNode.gain.value).toBe(0);
    expect(mixer.stems.get('guitar').gainNode.gain.value).toBe(0.8);

    // Solo vocals (guitar and backing should be muted by solo logic)
    mixer.setSolo('vocals', true);
    expect(mixer.stems.get('vocals').gainNode.gain.value).toBe(1.0);
    expect(mixer.stems.get('guitar').gainNode.gain.value).toBe(0);
    expect(mixer.stems.get('backing').gainNode.gain.value).toBe(0);

    // Unsolo vocals
    mixer.setSolo('vocals', false);
    expect(mixer.stems.get('guitar').gainNode.gain.value).toBe(0.8);
    expect(mixer.stems.get('backing').gainNode.gain.value).toBe(0); // still muted
  });

  it('disposes resources cleanly', async () => {
    mixer.addStemBuffer('guitar', { duration: 60 });
    await mixer.play(0);

    await mixer.dispose();

    expect(mixer.isPlaying).toBe(false);
    expect(mixer.stems.size).toBe(0);
    expect(mockAudioContext.close).toHaveBeenCalled();
  });
});
