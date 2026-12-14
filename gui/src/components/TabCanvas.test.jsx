import { describe, it, expect } from 'vitest';
import React from 'react';
import TabCanvas from './TabCanvas.jsx';

describe('TabCanvas Component', () => {
  it('exports valid TabCanvas React component function', () => {
    expect(typeof TabCanvas).toBe('function');
  });

  it('instantiates component element with expected props', () => {
    const sampleNotes = [
      { time: 1.0, string: 0, fret: 5, sus: 0.5 },
      { time: 2.0, string: 2, fret: 7, sus: 0.0 },
      { time: 3.5, string: 5, fret: 12, sus: 1.0 },
    ];

    const element = React.createElement(TabCanvas, {
      notes: sampleNotes,
      currentTime: 1.0,
      isPlaying: true,
      speed: 250,
      timeWindow: 4,
    });

    expect(element.type).toBe(TabCanvas);
    expect(element.props.notes).toEqual(sampleNotes);
    expect(element.props.currentTime).toBe(1.0);
    expect(element.props.isPlaying).toBe(true);
    expect(element.props.speed).toBe(250);
    expect(element.props.timeWindow).toBe(4);
  });
});
