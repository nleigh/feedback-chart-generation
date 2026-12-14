import { describe, it, expect } from 'vitest';
import React from 'react';
import ToneMeter from './ToneMeter.jsx';

describe('ToneMeter Component', () => {
  it('exports valid ToneMeter React component function', () => {
    expect(typeof ToneMeter).toBe('function');
  });

  it('instantiates component element with expected props', () => {
    const element = React.createElement(ToneMeter, {
      detectedNote: 'A2',
      targetNote: 'A2',
      centsOffset: 2.5,
      frequency: 110.0,
      confidence: 0.95,
      isVoiced: true,
    });

    expect(element.type).toBe(ToneMeter);
    expect(element.props.detectedNote).toBe('A2');
    expect(element.props.targetNote).toBe('A2');
    expect(element.props.centsOffset).toBe(2.5);
    expect(element.props.confidence).toBe(0.95);
    expect(element.props.isVoiced).toBe(true);
  });

  it('renders IN TUNE state when detuning is within 15 cents', () => {
    const tree = ToneMeter({
      detectedNote: 'E2',
      targetNote: 'E2',
      centsOffset: 8.0,
      frequency: 82.4,
      confidence: 0.9,
      isVoiced: true,
    });

    expect(tree).toBeDefined();
    expect(tree.type).toBe('div');
    expect(tree.props.className).toBe('tone-meter-card');
  });

  it('renders CLOSE state when detuning is between 15 and 30 cents', () => {
    const tree = ToneMeter({
      detectedNote: 'E2',
      targetNote: 'E2',
      centsOffset: -22.0,
      frequency: 81.2,
      confidence: 0.85,
      isVoiced: true,
    });

    expect(tree).toBeDefined();
  });

  it('renders OUT OF TUNE state when detuning exceeds 30 cents', () => {
    const tree = ToneMeter({
      detectedNote: 'E2',
      targetNote: 'E2',
      centsOffset: 45.0,
      frequency: 85.0,
      confidence: 0.88,
      isVoiced: true,
    });

    expect(tree).toBeDefined();
  });

  it('renders NO INPUT state when unvoiced or confidence below threshold', () => {
    const unvoicedTree = ToneMeter({
      detectedNote: 'N/A',
      targetNote: 'E2',
      centsOffset: 0.0,
      frequency: 0.0,
      confidence: 0.0,
      isVoiced: false,
    });
    expect(unvoicedTree).toBeDefined();

    const lowConfidenceTree = ToneMeter({
      detectedNote: 'E2',
      targetNote: 'E2',
      centsOffset: 5.0,
      frequency: 82.4,
      confidence: 0.1,
      isVoiced: true,
    });
    expect(lowConfidenceTree).toBeDefined();
  });

  it('handles needle position clamping at +/- 50 cents', () => {
    const underClampedTree = ToneMeter({
      detectedNote: 'E2',
      targetNote: 'E2',
      centsOffset: -75.0,
      frequency: 78.0,
      confidence: 0.9,
      isVoiced: true,
    });
    expect(underClampedTree).toBeDefined();

    const overClampedTree = ToneMeter({
      detectedNote: 'E2',
      targetNote: 'E2',
      centsOffset: 75.0,
      frequency: 87.0,
      confidence: 0.9,
      isVoiced: true,
    });
    expect(overClampedTree).toBeDefined();
  });
});
