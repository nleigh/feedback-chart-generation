import { describe, it, expect, vi } from 'vitest';
import React from 'react';
import { PipelineVisualizer } from './PipelineVisualizer.jsx';
import { PIPELINE_STAGES } from '../constants/pipelineStages.js';

describe('PipelineVisualizer Component', () => {
  it('exports valid component and stages array', () => {
    expect(typeof PipelineVisualizer).toBe('function');
    expect(Array.isArray(PIPELINE_STAGES)).toBe(true);
    expect(PIPELINE_STAGES.length).toBeGreaterThan(5);
  });

  it('instantiates component element with processing props', () => {
    const onSelectStage = vi.fn();
    const element = React.createElement(PipelineVisualizer, {
      status: 'processing',
      currentStep: 'demucs',
      events: [{ type: 'demucs', data: { message: 'Splitting stems' }, time: new Date() }],
      errorMessage: '',
      jobId: '05f48f61-60a4-4ae2-9235-eeb7ebd5e22e',
      sourceName: 'test_song.wav',
      onCancel: vi.fn(),
      onDownload: vi.fn(),
      onReset: vi.fn(),
      selectedStageId: null,
      onSelectStage,
    });

    expect(element.type).toBe(PipelineVisualizer);
    expect(element.props.status).toBe('processing');
    expect(element.props.jobId).toBe('05f48f61-60a4-4ae2-9235-eeb7ebd5e22e');
  });

  it('instantiates component element with completed props', () => {
    const element = React.createElement(PipelineVisualizer, {
      status: 'complete',
      currentStep: 'pipeline_complete',
      events: [],
      errorMessage: '',
      jobId: 'test-job',
      sourceName: 'song.mp3',
      onCancel: vi.fn(),
      onDownload: vi.fn(),
      onReset: vi.fn(),
      selectedStageId: 'crnn',
      onSelectStage: vi.fn(),
    });

    expect(element.type).toBe(PipelineVisualizer);
    expect(element.props.status).toBe('complete');
  });
});
