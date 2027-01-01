// @vitest-environment jsdom
import { render, screen, fireEvent, cleanup } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import PulseEditor from './PulseEditor';

function grid(phase = 0) {
  return Array.from({length: 18}, (_, i) => ({
    time: 0.5 * i + 10,
    measure: (i - phase) % 4 === 0 ? 1 + (i - phase) / 4 : -1,
  }));
}

const chart = { pulse: { choices: { original: grid(), bar_2: grid(1), bar_3: grid(2) } } };
const audioRef = { current: { currentTime: 0 } };
const props = { chart, audioRef, clipOffset: 10, windowStart: 10, playbackRate: 1 };
function taps(a, b) {
  audioRef.current.currentTime = a;
  fireEvent.click(screen.getByText('Tap first bar'));
  audioRef.current.currentTime = b;
  fireEvent.click(screen.getByText('Tap next bar'));
}

describe('Downbeat taps', () => {
  afterEach(() => {
    cleanup();
    vi.unstubAllGlobals();
  });

  it('displays quarter-note BPM and keeps count-in pulses and bar edges across 6/8 and 3/4', async () => {
    const beats = [10, 10.25, 10.5, 10.75, 11, 11.25, 11.5, 11.75, 12.25, 12.75, 13.25]
      .map((time, i) => ({ time, measure: ({ 1: 1, 7: 2, 10: 3 })[i] ?? -1 }));
    const mixed = {
      pulse: { choices: { original: beats } },
      meter_map: { time_signature_events: [
        { time: 11.75004, numerator: 3, denominator: 4 },
        { time: 10.25, numerator: 6, denominator: 8 },
      ] },
    };
    const ticks = [];
    vi.stubGlobal('AudioContext', class {
      currentTime = 0;
      async resume() {}
      close() {}
      createOscillator() {
        return {
          frequency: {}, connect: target => target,
          start: time => ticks.push(Number(time.toFixed(2))), stop() {},
        };
      }
      createGain() {
        return { gain: { setValueAtTime() {}, linearRampToValueAtTime() {}, exponentialRampToValueAtTime() {} }, connect() {} };
      }
    });
    const onLoop = vi.fn();
    render(<PulseEditor {...props} chart={mixed} onLoop={onLoop} />);
    fireEvent.click(screen.getByText(/Pulse & bars/));
    expect(screen.getByText('Bar 1 · 10.25 s · 120.0 BPM')).toBeTruthy();
    expect(screen.getByText('Bar 2 · 11.75 s · 120.0 BPM')).toBeTruthy();
    taps(0.25, 1.75);
    expect(screen.getByText('1.50 s per bar. Previewing Original.')).toBeTruthy();
    fireEvent.click(screen.getByText('Select & loop two bars'));
    expect(onLoop).toHaveBeenCalledWith({ start: 10.25, end: 13.25 });
    fireEvent.click(screen.getByText('Two-bar count-in'));
    await vi.waitFor(() => expect(ticks).toEqual([0.06, 0.31, 0.56, 0.81, 1.06, 1.31, 1.56, 2.06, 2.56]));
  });

  it('loops complete bars nearest the clip playhead and keeps the preview unlocked', () => {
    const onLoop = vi.fn();
    const onChange = vi.fn();
    const player = {current: {currentTime: 2.6}};
    render(<PulseEditor {...props} audioRef={player} onLoop={onLoop} onChange={onChange} />);
    fireEvent.click(screen.getByText(/Pulse & bars/));
    fireEvent.change(screen.getByLabelText('Preview pulse'), {target: {value: 'bar_2'}});
    fireEvent.click(screen.getByText('Select & loop two bars'));
    expect(onLoop).toHaveBeenCalledWith({start: 12.5, end: 16.5});
    player.current.currentTime = 8.5;
    fireEvent.click(screen.getByText('Select & loop two bars'));
    expect(onLoop).toHaveBeenLastCalledWith({start: 14.5, end: 18.5});
    expect(onChange).not.toHaveBeenCalled();
  });

  it('does not infer a missing final bar boundary', () => {
    const short = {pulse: {choices: {original: grid().slice(0, 8)}}};
    render(<PulseEditor {...props} chart={short} onLoop={vi.fn()} />);
    fireEvent.click(screen.getByText(/Pulse & bars/));
    expect(screen.getByText('Select & loop two bars').disabled).toBe(true);
    expect(screen.getByText('Two-bar count-in').disabled).toBe(true);
  });

  it('matches both taps on the song clock and refreshes the preview on undo and redo', () => {
    const onChange = vi.fn();
    const onSeek = vi.fn();
    const options = { ...props, onChange, onSeek };
    const view = render(<PulseEditor {...options} />);
    fireEvent.click(screen.getByText(/Pulse & bars/));
    taps(0.54, 2.47);
    expect(screen.getByLabelText('Preview pulse').value).toBe('bar_2');
    fireEvent.click(screen.getByText(/Bar 2 · 12.50/));
    expect(onSeek).toHaveBeenCalledWith(12.5);
    expect(onChange).not.toHaveBeenCalled();
    fireEvent.click(screen.getByText('Lock preview'));
    expect(onChange).toHaveBeenCalledWith('bar_2');
    for (const change of ['bar_2', null, 'bar_2']) {
      view.rerender(<PulseEditor {...options} change={change} />);
      expect(screen.getByLabelText('Preview pulse').value).toBe(change ?? 'original');
    }
  });

  it('rejects an unsupported phase even if the duration matches', () => {
    render(<PulseEditor {...props} />);
    fireEvent.click(screen.getByText(/Pulse & bars/));
    taps(1.5, 3.5);
    expect(screen.getByText(/No matching downbeats/)).toBeTruthy();
    expect(screen.getByLabelText('Preview pulse').value).toBe('original');
  });
});
