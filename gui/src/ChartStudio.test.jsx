// @vitest-environment jsdom
import { webcrypto } from 'node:crypto';
import { cleanup, render, screen, fireEvent, waitFor } from '@testing-library/react';
import { afterEach, describe, expect, it, vi, beforeEach } from 'vitest';
import ChartStudio from './ChartStudio';

const MOCK_CHART_LIST = {
  charts: [
    {
      chart_id: 'thinkin-bout-you-abc123',
      filename: 'Justice Der - Thinkin Bout You (TART Lead).feedpak',
      source_dir: 'output',
      title: 'Thinkin Bout You',
      artist: 'Justice Der',
      duration: 326.0,
      note_count: 2,
      stems: ['guitar', 'full', 'backing'],
    },
  ],
};

const MOCK_CHART_DATA = {
  chart_id: 'thinkin-bout-you-abc123',
  filename: 'Justice Der - Thinkin Bout You (TART Lead).feedpak',
  title: 'Thinkin Bout You',
  artist: 'Justice Der',
  duration: 326.0,
  capo: 0,
  open_midi: [40, 45, 50, 55, 59, 64],
  arrangement_id: 'lead',
  arrangement_name: 'Lead / Solo Guitar (TART V8)',
  arrangements: [
    { id: 'lead', name: 'Lead / Solo Guitar (TART V8)' },
    { id: 'rhythm', name: 'Rhythm Guitar (TART V8)' },
  ],
  sections: [
    { name: 'intro', number: 1, time: 0.0 },
    { name: 'solo', number: 1, time: 48.0 },
  ],
  levels: [
    { level: 1, name: 'Root Anchor', note_count: 1, notes: [] },
    { level: 5, name: 'Full Mastery', note_count: 2, notes: [] },
  ],
  stems: [
    { id: 'guitar', file: 'stems/guitar.ogg', default: true },
    { id: 'backing', file: 'stems/backing.ogg', default: false },
  ],
  beats: [{ time: 0.5, measure: 1 }],
  anchors: [{ time: 48.0, fret: 5, width: 4 }],
  notes: [
    {
      id: 'n-0000',
      t: 48.1,
      d: 0.25,
      string: 3,
      fret: 7,
      midi: 62,
      noteName: 'D4',
      layer: 'lead_foreground',
      techniques: [],
      valid_positions: [
        [2, 12],
        [3, 7],
        [4, 3],
      ],
    },
    {
      id: 'n-0001',
      t: 49.0,
      d: 0.25,
      string: 4,
      fret: 8,
      midi: 67,
      noteName: 'G4',
      layer: 'lead_foreground',
      techniques: [],
      valid_positions: [
        [3, 12],
        [4, 8],
        [5, 3],
      ],
    },
  ],
};

describe('ChartStudio', () => {
  afterEach(() => {
    cleanup();
    sessionStorage.clear();
    vi.unstubAllGlobals();
  });

  beforeEach(() => {
    vi.restoreAllMocks();
    vi.spyOn(HTMLMediaElement.prototype, 'pause').mockImplementation(() => {});
    HTMLCanvasElement.prototype.getContext = vi.fn(() => ({
      setTransform: vi.fn(),
      fillRect: vi.fn(),
      strokeRect: vi.fn(),
      beginPath: vi.fn(),
      moveTo: vi.fn(),
      lineTo: vi.fn(),
      stroke: vi.fn(),
      fill: vi.fn(),
      roundRect: vi.fn(),
      fillText: vi.fn(),
      save: vi.fn(),
      restore: vi.fn(),
      setLineDash: vi.fn(),
    }));
  });

  it('leaves the loop for a meter change or a distant repeat without clearing the selection', async () => {
    const original = Array.from({ length: 13 }, (_, i) => ({
      time: 0.25 + i * 0.25, measure: i % 6 ? -1 : 1 + i / 6,
    }));
    const chart = {
      ...MOCK_CHART_DATA, chart_id: 'practice', beats: original,
      pulse: { choices: { original } },
      meter_map: { time_signature_events: [
        { time: 0.25, measure: 1, numerator: 6, denominator: 8 },
        { time: 3.25, measure: 3, numerator: 4, denominator: 4 },
      ] },
    };
    vi.stubGlobal('fetch', vi.fn(async url => {
      if (url.endsWith('/charts')) return Response.json({ charts: [chart] });
      if (url.endsWith('/practice')) return Response.json(chart);
      if (url.endsWith('/edit')) return Response.json({ summary: {
        preview: 'confirmed', section: 'Verse', start: 0.25, end: 3.25,
        candidates: [{ id: 'second', start: 8, section: 'Return', shift: 0, edits: [], preserved: [], drift_ms: 0 }],
      } });
      return new Response(null, { status: 404 });
    }));
    render(<ChartStudio apiBase="" authHeaders={() => ({})} />);
    fireEvent.click(await screen.findByText(/Pulse & bars/));
    fireEvent.click(screen.getByText('Select & loop two bars'));
    const loop = screen.getByLabelText('Loop Region');
    fireEvent.click(screen.getByText('Bar 1 · 6/8'));
    expect(loop.checked).toBe(true);
    fireEvent.click(screen.getByText('Bar 3 · 4/4'));
    expect(loop.checked).toBe(false);
    expect(document.querySelector('audio').currentTime).toBe(3.25);
    fireEvent.click(loop);
    fireEvent.click(screen.getByText('Pin and compare repeats'));
    fireEvent.click(await screen.findByText('Seek'));
    expect(loop.checked).toBe(false);
    expect(document.querySelector('audio').currentTime).toBe(8);
    expect(screen.getByText(/Pinned Verse/)).toBeTruthy();
    expect(screen.getByText('Pin and compare repeats').disabled).toBe(false);
  });

  it('keeps edited pulse and redo history after an unconfirmed export and a reload', async () => {
    vi.stubGlobal('crypto', webcrypto);
    const original = [{ time: 0.5, measure: -1 }, { time: 1, measure: 1 }, { time: 1.5, measure: -1 }];
    const half = [original[0], original[1]];
    const chart = {
      ...MOCK_CHART_DATA, chart_id: 'practice', source_sha256: 'f'.repeat(64), beats: original,
      pulse: { choices: { original, half } },
      meter_map: { time_signature_events: [{ time: 1, measure: 1, numerator: 6, denominator: 8 }] },
    };
    const exports = [];
    vi.stubGlobal('fetch', vi.fn(async (url, options) => {
      if (url.endsWith('/charts')) return Response.json({ charts: [chart] });
      if (url.endsWith('/practice')) return Response.json(chart);
      if (url.endsWith('/export')) {
        exports.push(JSON.parse(options.body));
        return Response.json({ validated: false });
      }
      if (url.endsWith('/edit')) return Response.json({ notes: chart.notes.slice(1), anchors: [] });
      return new Response(null, { status: 404 });
    }));
    const open = () => render(<ChartStudio apiBase="" authHeaders={() => ({})} />);
    const originalTab = open();
    fireEvent.click(await screen.findByText('Bar 1 · 6/8'));
    expect(document.querySelector('audio').currentTime).toBe(1);
    fireEvent.click(screen.getByText(/Pulse & bars/));
    fireEvent.change(screen.getByLabelText('Preview pulse'), { target: { value: 'half' } });
    fireEvent.click(screen.getByText('Lock preview'));
    fireEvent.click(screen.getByRole('button', { name: /Naturalize Chords · Whole arrangement/i }));
    fireEvent.click(await screen.findByRole('button', { name: /Undo \(2\)/ }));
    fireEvent.click(screen.getByRole('button', { name: /Validate & Export/i }));
    await screen.findByText(/could not confirm a validated export/);
    expect(exports[0]).toMatchObject({ beats: half, pulse_choice: 'half', source_sha256: chart.source_sha256 });
    originalTab.unmount();
    open();
    await screen.findByText(/Recovered the draft/);
    expect(screen.getByLabelText('Preview pulse').value).toBe('half');
    fireEvent.click(screen.getByRole('button', { name: /Redo/ }));
    expect(screen.getByRole('button', { name: /Undo \(2\)/ })).toBeTruthy();
  });

  it('loads available charts and exports a validated .feedpak on click', async () => {
    const fetchMock = vi.fn(async (url) => {
      const target = String(url);
      if (target.endsWith('/api/studio/charts')) {
        return { ok: true, json: async () => MOCK_CHART_LIST };
      }
      if (target.endsWith('/api/studio/charts/thinkin-bout-you-abc123')) {
        return { ok: true, json: async () => MOCK_CHART_DATA };
      }
      if (target.includes('?arrangement_id=')) {
        const arrangement_id = new URL(target).searchParams.get('arrangement_id');
        return { ok: true, json: async () => ({ ...MOCK_CHART_DATA, arrangement_id }) };
      }
      if (target.endsWith('/edit')) {
        return { ok: true, json: async () => ({ notes: MOCK_CHART_DATA.notes.slice(1) }) };
      }
      if (target.includes('/stems/')) {
        return { ok: false, status: 404 };
      }
      if (target.endsWith('/qa-plan')) {
        return {
          ok: true,
          json: async () => ({
            qa_mode: 'frontier',
            muddy_wound_count: 1,
            large_jump_count: 2,
            technique_tag_count: 3,
            grip_flag_count: 1,
            grip_flags: [{ time: 9.3925, span: 12, carried_count: 1, duplicate_strings: false, compact_assignments: 0 }],
          }),
        };
      }
      if (target.endsWith('/export')) {
        return {
          ok: true,
          json: async () => ({
            chart_id: 'thinkin-studio-999',
            filename: 'Justice Der - Thinkin Bout You (Studio).feedpak',
            validated: true,
            note_count: 2,
            bytes: 150000,
            synced_feedback_path: 'C:/feedback/lib/out.feedpak',
            musicxml: '<score-partwise version="4.0"></score-partwise>',
          }),
        };
      }
      return { ok: true, json: async () => ({}) };
    });
    vi.stubGlobal('fetch', fetchMock);

    render(<ChartStudio apiBase="http://localhost:8000" authHeaders={() => ({})} />);

    await waitFor(() => {
      expect(screen.getByTestId('interactive-tab-canvas')).toBeTruthy();
    });

    expect(screen.getByText(/Interactive Collaborative Chart Studio/i)).toBeTruthy();

    const qaSelect = screen.getByLabelText(/Stage 8-9 QA backend/i);
    fireEvent.change(qaSelect, { target: { value: 'frontier' } });
    fireEvent.click(screen.getByRole('button', { name: /Audit QA Plan/i }));

    await waitFor(() => {
      expect(screen.getByText(/QA Plan \(frontier\)/i)).toBeTruthy();
    });
    fireEvent.click(screen.getByText('1 grip flag'));
    expect(screen.getByText(/12-fret span · 1 already ringing/)).toBeTruthy();
    fireEvent.click(screen.getByRole('button', { name: '9.393 s' }));
    expect(document.querySelector('audio').currentTime).toBe(9.3925);

    const exportBtn = screen.getByRole('button', { name: /Validate & Export \.feedpak/i });
    fireEvent.click(exportBtn);

    await waitFor(() => {
      expect(screen.getByText(/Validated & exported/i)).toBeTruthy();
      expect(screen.getByText(/Download/i)).toBeTruthy();
    });
    expect(screen.getByRole('button', { name: /Naturalize Chords · Whole arrangement/i })).toBeTruthy();
    fireEvent.click(screen.getByRole('button', { name: /intro 1 \(0s\)/i }));
    fireEvent.click(screen.getByRole('button', { name: /Naturalize Chords · Region/i }));
    await screen.findByText(/Local draft/);
    expect(screen.queryByText(/Download/i)).toBeNull();
    expect(screen.queryByLabelText('Dynamic difficulty level')).toBeNull();
    const arrangement = screen.getByLabelText('Arrangement');
    fireEvent.change(arrangement, { target: { value: 'rhythm' } });
    await screen.findByLabelText('Dynamic difficulty level');
    expect(screen.queryByText(/Local draft/)).toBeNull();
    fireEvent.change(arrangement, { target: { value: 'lead' } });
    await screen.findByText(/Local draft/);
    fireEvent.click(screen.getByRole('button', { name: /Undo/i }));
    expect(screen.getByLabelText('Dynamic difficulty level')).toBeTruthy();
    expect(screen.queryByText(/Download/i)).toBeNull();
  });
});
