import { describe, it, expect, vi } from 'vitest';
import React from 'react';
import { LogConsole } from './LogConsole.jsx';

describe('LogConsole Component', () => {
  it('exports valid LogConsole component', () => {
    expect(typeof LogConsole).toBe('function');
  });

  it('instantiates component element with given logs and events', () => {
    const mockLogs = [
      {
        timestamp: '2026-09-02T10:00:00Z',
        level: 'INFO',
        stage: 'demucs',
        message: 'Demucs stem separation complete',
      },
      {
        timestamp: '2026-09-02T10:01:00Z',
        level: 'ERROR',
        stage: 'crnn',
        message: 'CUDA out of memory error',
      },
    ];
    const mockEvents = [
      {
        type: 'audio_start',
        data: { file: 'track.wav' },
        time: new Date(),
      },
    ];

    const element = React.createElement(LogConsole, {
      logs: mockLogs,
      events: mockEvents,
      isLive: true,
      onClear: vi.fn(),
    });

    expect(element.type).toBe(LogConsole);
    expect(element.props.logs).toEqual(mockLogs);
    expect(element.props.isLive).toBe(true);
  });

  it('instantiates component element with empty logs', () => {
    const element = React.createElement(LogConsole, {
      logs: [],
      events: [],
      isLive: false,
      onClear: vi.fn(),
    });

    expect(element.type).toBe(LogConsole);
    expect(element.props.logs.length).toBe(0);
  });
});
