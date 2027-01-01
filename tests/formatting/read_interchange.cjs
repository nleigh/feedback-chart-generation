const fs = require('node:fs');
const { importer, midi, Settings } = require(process.argv[2]);
const score = importer.ScoreLoader.loadScoreFromBytes(new Uint8Array(fs.readFileSync(process.argv[3])));
const events = [];
const techniques = [];
for (const bar of score.tracks[0].staves[0].bars) {
  for (const beat of bar.voices[0].beats) {
    for (const note of beat.notes) {
      if (note.isTieDestination) continue;
      techniques.push({
        tick: beat.absolutePlaybackStart,
        string: note.string,
        bend: (note.bendPoints ?? []).map(p => [p.offset, p.value]),
        slide: note.slideTarget?.fret ?? null,
      });
      let last = note;
      while (last.tieDestination) {
        const next = last.tieDestination;
        if (next.beat.absolutePlaybackStart !== last.beat.absolutePlaybackStart + last.beat.playbackDuration ||
            next.string !== note.string || next.realValue !== note.realValue) {
          throw new Error('Broken tie');
        }
        last = next;
      }
      events.push([note.string, note.fret, note.realValue, beat.absolutePlaybackStart,
        last.beat.absolutePlaybackStart + last.beat.playbackDuration]);
    }
  }
}
const output = new midi.MidiFile();
new midi.MidiFileGenerator(score, new Settings(), new midi.AlphaSynthMidiFileHandler(output)).generate();
const center = midi.MidiFileGenerator.getPitchWheel(0);
const semitone = midi.MidiFileGenerator.getPitchWheel(2) - center;
const wheelScale = 2 ** (32 - 14);
const bends = output.events.filter(e => e.noteKey !== undefined && Number.isFinite(e.value))
  .map(e => [e.tick, e.noteKey, (e.value / wheelScale - center) / semitone]);
console.log(JSON.stringify({ events, techniques, bends, tempo: score.tempo, meters: score.masterBars.map(b => [b.timeSignatureNumerator, b.timeSignatureDenominator]) }));
