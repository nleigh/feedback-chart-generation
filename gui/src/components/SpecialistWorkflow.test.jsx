import { describe, it, expect, vi } from 'vitest';
import { renderToStaticMarkup } from 'react-dom/server';
import { JSDOM } from 'jsdom';
import { FileDropzone } from './FileDropzone';
import { PipelineVisualizer } from './PipelineVisualizer';

describe('Specialist generation and QA', () => {
  it('shows conversion changes for the available downloads and marks missing data', () => {
    const show = (gp5_interchange, musicxml_interchange) => new JSDOM(renderToStaticMarkup(
      <PipelineVisualizer status="complete" workflow="specialist" report={{
        additional_formats: ['gp5', 'musicxml'], gp5_interchange, musicxml_interchange,
      }} />
    )).window.document;
    expect(show().body.textContent).toContain('Conversion details unavailable');
    const changes = [
      { event: 1, string: 0, fret: 2, attack_s: 0, gp5_fret: 2, attack_shift_ms: -15, release_shift_ms: 5, truncated: true, omitted: ['bend'] },
      { event: 2, string: 1, fret: 3, attack_s: 1, dropped: 'attack_overflow', omitted: [] },
    ];
    const part = { track: 1, name: 'Lead', source_events: 3, tie_segments: 1, changes };
    const doc = show({ source_bpm: 120.4, gp5_bpm: 120, parts: [part] },
      { musicxml_bpm: 121, parts: [{ ...part, changes: [] }] });
    expect(doc.body.textContent).toContain('2 of 3 events changed · 1 dropped');
    expect(doc.querySelector('tbody').textContent).toContain('Shortened at reattack · Omitted bend');
    expect(doc.querySelector('tbody').textContent).toContain('Dropped overlapping attack');
    expect(doc.querySelector('[aria-label="MusicXML conversion"]').textContent).toContain('No measured changes across 3 events.');
  });

  it('requires an explicit QA selection before launch', () => {
    const props = { file: { name: 'song.wav', size: 100 }, onStartPipeline: vi.fn() };
    const unselected = new JSDOM(renderToStaticMarkup(<FileDropzone {...props} />)).window.document;
    expect(unselected.querySelector('.start-btn').disabled).toBe(true);
    expect(unselected.querySelector('#qa-mode').value).toBe('');
    const selected = new JSDOM(renderToStaticMarkup(<FileDropzone {...props} qaMode="none" />)).window.document;
    expect(selected.querySelector('.start-btn').disabled).toBe(false);
    expect(selected.querySelector('#melody-mode').value).toBe('adaptive');
    expect(selected.querySelector('#compact-grips').value).toBe('false');
    const instrument = new JSDOM(renderToStaticMarkup(<FileDropzone {...props} qaMode="none" melodyMode="instrument" compactGrips />)).window.document;
    expect(instrument.querySelector('#melody-mode').value).toBe('instrument');
    expect(instrument.querySelector('#compact-grips').value).toBe('true');
  });

  it.each(['skipped', 'pending_review', 'unavailable', 'performed_unverified'])('does not turn %s QA green when generation finishes', (qaStatus) => {
    const qa = { mode: qaStatus === 'skipped' ? 'none' : 'both', status: qaStatus, completed: false, local: 'unavailable', frontier: 'pending_review' };
    const html = renderToStaticMarkup(<PipelineVisualizer status="complete" workflow="specialist" currentStep="pipeline_complete" report={{ qa_completion: qa }} onDownloadFrontier={vi.fn()} />);
    const document = new JSDOM(html).window.document;
    const node = [...document.querySelectorAll('.stage-node')].find((button) => button.textContent.includes('Arrangement & Technique QA'));
    expect(node.classList.contains('completed')).toBe(false);
    expect(node.textContent).toContain(qaStatus.toUpperCase());
    expect(document.querySelector('[role="status"]').textContent).toContain('No verified QA completion receipt');
    expect(html).toContain('Download frontier review packet');
  });

  it('shows the blind listening download only when the job reports a packet', () => {
    const qa = { mode: 'both', status: 'pending_review', completed: false, local: 'performed_unverified', frontier: 'pending_review' };
    for (const ready of [true, false]) {
      const html = renderToStaticMarkup(<PipelineVisualizer status="complete" workflow="specialist" report={{ qa_completion: qa, rhythm_listening_available: ready, keyboard_listening_available: !ready, vocal_octave_listening_available: ready }} onDownloadRhythmListening={vi.fn()} onDownloadKeyboardListening={vi.fn()} onDownloadVocalOctaveListening={vi.fn()} />);
      expect(html.includes('Download rhythm listening packet')).toBe(ready);
      expect(html.includes('Download keyboard listening packet')).toBe(!ready);
      expect(html.includes('Download vocal octave listening packet')).toBe(ready);
      expect(html).toContain('No verified QA completion receipt');
    }
  });

  it('shows the actual models and the remaining review step', () => {
    const report = {
      qa_completion: { mode: 'both', status: 'pending_review', completed: false, local: 'performed_unverified', frontier: 'pending_review', vocal_octave_warning_count: 1 },
      model_summary: { separation: 'BS-Roformer', pitch_detection: 'TART (fine-tuned Stage 1)', fretboard_voicing: 'AudioFret', corroboration: 'MuScriptor LoRA (program 29)' },
    };
    const html = renderToStaticMarkup(<PipelineVisualizer workflow="specialist" status="complete" report={report} />);
    const document = new JSDOM(html).window.document;
    const models = document.querySelector('[aria-label="Models used in this chart"]');
    expect([...models.querySelectorAll('dd')].map((item) => item.textContent)).toEqual(Object.values(report.model_summary));
    expect(document.querySelector('[role="status"]').textContent).toContain('Frontier review is still pending.');
    expect(document.querySelector('[role="status"]').textContent).toContain('Vocal octave review needed for 1 note.');
  });
});
