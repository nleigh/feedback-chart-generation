// @vitest-environment jsdom
import { afterEach, describe, it, expect, vi } from 'vitest';
import React from 'react';
import { cleanup, fireEvent, render, screen } from '@testing-library/react';
import { FileDropzone } from './FileDropzone.jsx';

afterEach(cleanup);

describe('FileDropzone Component', () => {
  it('shows advertised backends and preserves the FeedPak when toggling GP5', () => {
    const onChange = vi.fn();
    const advertised = {
      presets: [{ id: 'default', description: 'Default (Studio Quality)', exporters: ['feedpak', 'musicxml'] }],
      stages: {
        separator: [{ id: 'bs_roformer', description: 'BS-Roformer', available: false }],
        pitch_transcriber: [{ id: 'my-guitar-model', description: 'Local guitar plugin' }],
        corroborator: [{ id: 'off', description: 'Off' }],
        exporter: [{ id: 'gp5', description: 'Guitar Pro 5', available: true }],
      },
    };
    render(<FileDropzone pipelineCapabilities={advertised} onPipelineOptionsChange={onChange} />);
    fireEvent.click(screen.getByText('Pipeline Preset & Models'));
    expect(screen.getByText('Local guitar plugin').value).toBe('my-guitar-model');
    expect(screen.getByText('BS-Roformer (setup required)').value).toBe('roformer');
    fireEvent.click(screen.getByLabelText('Guitar Pro 5'));
    expect(onChange).toHaveBeenLastCalledWith({ exporters: 'feedpak,musicxml,gp5' });
  });

  it('collapses model options by default and lets users override or inherit a model', () => {
    const onChange = vi.fn();
    const { rerender } = render(<FileDropzone onPipelineOptionsChange={onChange} />);
    const summary = screen.getByText('Pipeline Preset & Models');
    expect(summary.closest('details').open).toBe(false);
    fireEvent.click(summary);
    expect(summary.closest('details').open).toBe(true);
    const preset = screen.getByLabelText('Pipeline preset');
    expect(preset.value).toBe('default');
    const separator = screen.getByLabelText('Stem separator');
    expect(separator.value).toBe('');
    fireEvent.change(separator, { target: { value: 'stem_fission' } });
    expect(onChange).toHaveBeenLastCalledWith({ separator: 'stem_fission' });
    fireEvent.change(preset, { target: { value: 'low_vram' } });
    expect(onChange).toHaveBeenLastCalledWith({ preset: 'low_vram' });

    const options = { preset: 'low_vram', separator: 'roformer', corroborator: 'yourmt3' };
    rerender(<FileDropzone pipelineOptions={options} onPipelineOptionsChange={onChange} />);
    fireEvent.change(screen.getByLabelText('Stem separator'), { target: { value: '' } });
    expect(onChange).toHaveBeenLastCalledWith({ ...options, separator: '' });
    fireEvent.change(screen.getByLabelText('Pitch detector'), { target: { value: 'muscriptor_lora' } });
    expect(onChange).toHaveBeenLastCalledWith({ ...options, stage1_backend: 'muscriptor_lora', corroborator: '' });
  });

  it('exports valid FileDropzone React component function', () => {
    expect(typeof FileDropzone).toBe('function');
  });

  it('instantiates component element with default upload props', () => {
    const onFileSelect = vi.fn();
    const element = React.createElement(FileDropzone, {
      file: null,
      onFileSelect,
      onFileClear: vi.fn(),
      jobIdInput: '',
      onJobIdInputChange: vi.fn(),
      onLoadJob: vi.fn(),
      onStartPipeline: vi.fn(),
      isUploading: false,
      disabled: false,
    });

    expect(element.type).toBe(FileDropzone);
    expect(element.props.file).toBeNull();
    expect(element.props.isUploading).toBe(false);
  });

  it('instantiates component element with selected file props', () => {
    const testFile = new File(['dummy audio'], 'song.wav', { type: 'application/octet-stream' });
    const element = React.createElement(FileDropzone, {
      file: testFile,
      onFileSelect: vi.fn(),
      onFileClear: vi.fn(),
      jobIdInput: '',
      onJobIdInputChange: vi.fn(),
      onLoadJob: vi.fn(),
      onStartPipeline: vi.fn(),
      isUploading: false,
      disabled: false,
    });

    expect(element.type).toBe(FileDropzone);
    expect(element.props.file.name).toBe('song.wav');
  });
});
