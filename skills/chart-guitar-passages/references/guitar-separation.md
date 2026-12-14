# Guitar separation and TART troubleshooting

## Choose the input

A genuine isolated performance of the requested part is the most direct input. For a stereo mix, **BS-Roformer-SW (`$MODELS_DIR/guitar-separation/bs-roformer/BS-Roformer-SW.ckpt`)** is the V7/V8 default six-stem guitar separator (significantly cleaner than `htdemucs_6s`, lifting blind 7-song Raw TART Pitch@50 from `0.533 → 0.571` and freeing VRAM via `del sep; gc.collect(); torch.cuda.empty_cache()`). When BS-RoFormer is unavailable, six-source Demucs `htdemucs_6s` serves as fallback (the ordinary four-source model groups guitar into “other”). Retain the full mix, guitar and drums with identical time origins. Have the player compare the line in the mix and stem to catch guitar lost during separation.

Use the native TART backend for local inference with compatible, independently supplied weights. Legacy training requires a separate authorized installation. See [model setup](../../../docs/getting-started.md).

For two overlapping guitarists, try a role-specific separator on the input it was trained to receive. One local route is Sound Razor’s `split-guitar` on the **stereo 44.1 kHz guitar stem**. Its listra92 checkpoint estimates lead and the program writes the remaining signal as rhythm. A clean reconstruction from summing those two files checks the wiring only. The residual can contain lead, and the estimated lead can contain chords played by the rhythm guitarist. Keep an unprocessed all-guitar control.

### Root-cause safeguards (Demucs misrouting and Sound Razor register trap)

- **Demucs clean-guitar-to-vocals misrouting**: When a warm neck-pickup or solo clean guitar plays in the 200–1200 Hz band without sung vocals, `htdemucs_6s` can route up to 85% of the guitar signal into `vocals.wav` or `other.wav`, leaving `guitar.wav` below `-42 dBFS`. Before transcription, run `src.audio.multimodal_stem_fusion.fuse_misrouted_guitar_stem_files` to recover the non-percussion harmonic guitar stem (`guitar + vocals + other + piano`).
- **Sound Razor (`listra92`) register trap**: Do not transcribe `lead.wav` in isolation as the primary chart source. When a Lead part drops from a high-neck hook down to open-position chords or arpeggios (`B2–D4`), `listra92` can strip the fundamentals into `rhythm.wav` while leaving only their 2nd harmonics (`2×f0`) in `lead.wav`. Always transcribe the full/fused guitar stem and use `lead.wav` vs. `rhythm.wav` as a soft 3-regime attribution signal via `src.ml.lead_tab_refiner.refine_lead_tab` or `tart_passage.py --refine --audio guitar.wav --lead-stem lead.wav --rhythm-stem rhythm.wav`.

## Follow the player through the phrase

Loop a 16–32 second phrase. Find a recurring line by its contour, tone, attacks, stereo placement or a repeat where the accompaniment drops away. Mark when that player enters and rests. Check both sides of a hand-off. A recognizable lead can play chords, a rhythm guitar can play a melody, and either can be louder. If two readings survive, save the alternatives and say what a listener or isolated recording could settle.

With synchronized WAVs, draw the full guitar and both estimates together. The shared spectral scale and dBFS levels show whether a bright-looking part is genuinely prominent. A short view cut from a quiet section can make leakage look loud if each panel is normalized independently.

~~~powershell
python role_view.py --guitar guitar.wav --lead lead.wav --rhythm rhythm.wav --origin 30 --start 42 --end 50 --output roles.png
~~~

Use `skills/chart-guitar-passages/scripts/role_view.py` with the project venv. The CLI expects already aligned files. It combines stereo channel power for the display to preserve hard-panned or out-of-phase content. A useful listening check switches among mix, guitar, lead and residual at the same song time and with the same playback gain. Label any normalized audition separately.

## Check what the tab actually plays

In TART, raw MIDI contains stage-one pitches. The JAMS `tab_note` contains both that pitch and the final string/fret. Score the latter as the playable output. Extract just the target and record disagreements with the bundled `skills/chart-guitar-passages/scripts/tart_passage.py`.

~~~powershell
python tart_passage.py tart.jams --origin 30 --start 42 --end 50 --output original
~~~

The command writes `notes.json` for `passes.py freeze` and `audit.json` with original detected pitch, sounding pitch and adjacent same-string overlaps longer than 15 ms. Supply six low-to-high effective open MIDI pitches with `--open-midi` for another supported tuning. Check the arrangement’s capo and fret convention before converting. A pitch disagreement within a simultaneous chord can be a swap between voices with the same set of sounding pitches. For an actual discrepancy, inspect the attack, harmonics and likely chord shape before editing. A short same-string overlap can be harmless timing scatter. For independent sustained pitches, try a second string before shortening or deleting a note.

## Compare improvements

For a test of two active players, have an intake script count pitch/onset overlap between the two authored arrangements before selecting the excerpt. Hide the notes, song identity and overlap count from the reviewer. A passage where both charts have identical notes can test transcription, while a passage where they differ tests role assignment. Keep a separate test for a resting player.

When a melody outlasts clipped accompaniment, mark its entrance before editing individual frets. Recheck the lower voice as the melody lands. Compare both stems across a second occurrence for a simultaneous double-stop and for fresh attacks during the sustain. A sparse edit can identify the right player and still omit the lower half of a chord. Record both the correct notes it loses and the extras it removes.

Hold tempo, tuning, onset tolerance, target interval, TART weights and context fixed when testing a separator. Compare identical targets under the full mix, all-guitar stem and estimated lead where available. Preserve every arm, including a silent output. Count pitch and exact-fingering matches, missed references and extras at 50 ms. A decline in extras can also mean the separator erased the desired line. Display an empty-reference passage using its extra count. Freeze any edits before revealing the target reference. Check agreement with a rhythm reference afterward to explain role ambiguity, and keep it separate from lead accuracy. Check playable conflicts and ask a player to judge the part independently of the authored chart.

For a Windows TART failure, inspect the per-run `inference.log`, `pulse.json` and model hashes. Use the installed wrapper with a fresh output directory. Its shared upstream results folder has a one-job lock. Keep technique-feature caches per input because the classifier can key features by reused chunk filenames. If the separator output looks empty, compare RMS and the original mix first. Confirm each inference generated a fresh JAMS, MIDI and MusicXML before assigning the silence to the model.

## Worked Reference Examples from Benchmark & Looper Studies

### Example 1: Clean/Neck-Pickup Guitar Misrouted to Vocals (Case K — Solo Looper Study)
- **Symptom**: Legacy pipeline produced only `94` notes across a 329s solo/looper guitar track; `mix_stems/guitar.wav` dropped to `-46..-93 dBFS` for 70% of the song while `mix_stems/vocals.wav` sat at `-26 dBFS` despite zero human vocals.
- **Fix**: Run `fuse_misrouted_guitar_stem_files(stems, "guitar_fused.wav", has_sung_lyrics=False)` before TART, then run `refine_lead_tab` + `separate_repeating_loop_and_lead` to split the repeating 2-bar `Em7 – D – Gmaj7 – A` loop from the `956`-note Lead melody/solo stream.

### Example 2: Sound Razor (`listra92`) Register Trap & Out-of-Phase Stereo (Case E — Dual-Guitar Rock Study)
- **Symptom**: After a high-neck intro hook (`frets 12–15`), Lead drops to open-position chords (`A`) and chorus arpeggios (`Bm: B2–F#3–D4–B3`). Sound Razor routed the `B2–B3` fundamentals into `rhythm.wav` (`-21.0 dBFS`) and left only their 2nd harmonics (`D5, C#5, F#5, G5`) in `lead.wav` (`-34.0 dBFS`, `lead - rhythm = -12.9 dB`). In addition, double-tracked stereo channels were out of phase (`L ≈ -R`), cancelling in a naive mono sum.
- **Fix**: Always compute spectral energy via stereo channel power (`_power_rfft_spectrum`) and check the global `lead - rhythm` RMS regime. When `-18 dB <= lead - rhythm < -2 dB` (Regime 3 Register Trap), transcribe `guitar.wav` fundamentals directly (`6/8` exact matches) rather than `lead.wav` (`1/8` pitch, `0/8` exact).

### Example 3: Dotted-Eighth Delay Echoes, Semitone Mainlobe Bleed & 9th–12th Closed Arpeggio Box (Case F — Delayed Arpeggio Study)
- **Symptom**: Continuous sixteenth-note arpeggio (`G3, B3, C4, E4, G4`) with a $\tau \approx 328\text{ ms}$ delay pedal. Every `G4` delay echo lands simultaneously with the next picked arpeggio note (`C4` or `B3`), keeping broadband `rms_db` loud (`-21 dBFS`) while narrowband `h1_db(G4)` drops by $-8\text{ to }-16\text{ dB}$. Standard $70\text{ ms}$ STFT windows also leaked `B3 (246.9 Hz)` into `C4 (261.6 Hz)` ($\Delta f = 14.7\text{ Hz}$). Raw TART placed the arpeggio at frets `0–5` (`0/41` exact string+fret).
- **Fix**:
  1. Measure delay-tap decay on narrowband `h1_db` (eliminating all `G4` echoes).
  2. Verify adjacent semitones with a $139\text{ ms}$ H1 window + $70\text{ ms}$ H2 window (`41/41` = `100%` Lead pitch recall, `0.901` F1 in blind review).
  3. Because `{55, 59, 60, 64, 67}` is a monophonic arpeggio that fits on 3 adjacent all-fourths strings (`A2, D3, G3`) at frets `9–12` (`s1f10, s2f9, s2f10, s3f9, s3f12`) with zero open strings, `_detect_closed_box_arpeggio_center` shifts Viterbi decoding to `center = 10.5`, recovering `37/41` (`90.2%`) exact string+fret matches automatically.

### Example 4: Repeated-Pitch Funk/Ska Chops & Power-Octave Riffs (Cases G, H, I)
- **Symptom**: In rhythmic ska upstrokes (Case H, `C#m` triad `3:6, 4:5, 5:4` repeated every `0.418s`), funk pedal-tone riffs (Case I, repeated `E3 = 52` on `A2` fret 7 alternating with open `E2 = 40`), and rock octave double-stops (Case G, `s1f4 C#3 + s3f6 C#4`), an overly broad delay or retrigger filter can mistake the song's periodic eighth/sixteenth-note picking grid (`Loud -> Quiet -> Loud` downstroke/upstroke alternation) for a delay pedal or merge consecutive picks into a single long sustain.
- **Fix**:
  1. **Chord & Double-Stop De-Echo Immunity**: Never treat a multi-note chord hit (`cluster_size >= 2` outside a monophonic arpeggio box) as a passive single-note delay echo.
  2. **Alternate-Picking Grid Lookahead**: Before classifying a quieter repeat at $t_0 + \tau$ as a delay echo, check $t_0 + 2\tau$; if a louder re-pick (`+1.5 dB` above $t_0 + \tau$) occurs on the next beat grid position, keep the event as an intentional upstroke/pedal pick.
  3. **High-Neck-Only Open-String Glitch Gate**: Only re-fret isolated open-string `0` events when the local $\pm 1.6\text{ s}$ fretted median is genuinely in the high neck (`>= 10.0` with `min(local_fretted) >= 7`), preserving intentional open-string pedal tones inside mid-neck (`frets 5–7`) funk and rock riffs.

### Example 5: Baritone/Low-Register Monophonic Post-Punk Melody (Case J)
- **Symptom**: Monophonic Lead line climbing from `G2 (43)` and `C3 (48)` up to `Eb4 (63)` across frets `6–10` (`0:8 -> 1:10 -> 2:10 -> 3:8 -> 3:7 -> 2:8 -> 1:8`) with chorus/flanger modulation creating coincident `+12 semitone` octave ghosts (`C3 + C4`, `Eb3 + Eb4`). Raw TART placed `C3` and `G3` in open/low position (`1:3`, `2:5`, scoring `8/17` exact string+fret).
- **Fix**: Coincident octave ghost removal + Pass-2 sliding $\pm 2.0\text{ s}$ fret-box re-anchoring pulls the low-fret outliers into the active `frets 6–10` box, boosting Pitch recall to `15/17` at 50 ms (`16/17 = 94.1%` at 100 ms) and Exact String+Fret matches from `8/17` (`0.314` F1) to `12/17` (`0.471` F1).

### Example 6: Beat-Grid Phase Offset ($\Delta t_{\text{grid}}$), Percussive Fret-Hand Mutes & Brass/Horn Bleed (Cases G, H, I)
- **Beat-grid phase offset (Case G)**: Raw and refined TART achieve `17/25` (`68.0%`) pitch recall at `100 ms` tolerance (`12/25` exact octave double-stops `1:4 + 3:6`) but only `3/25` at `50 ms` because the reference beat grid sits `55–65 ms` offset from the physical audio transients across the excerpt. Always compare 25 / 50 / 100 ms tolerances in `skills/chart-guitar-passages/scripts/passes.py score` before diagnosing a detector miss.
- **Percussive off-beat fret-hand mutes**: Human-authored lead charts sometimes represent percussive ska chops between `C#m` upstrokes (`3:6, 4:5, 5:4`) as muted open-string events (`3:0, 4:0, 5:0`). Pitched Stage-1 detectors only emit the pitched triads (`100%` recall on all `16/16` pitched chord tones); check broadband onset flux in `packet.py` when a passage includes percussive scratch/mute strokes.
- **Sustained horn/brass bleed in `guitar.wav` (Case I)**: `htdemucs_6s` leaks upper-register brass section stabs (`B3, D4, G4`) into `guitar.wav` above the low single-note funk guitar riff (`E2–G3`). Distinguish guitar attacks (`< 15 ms` impulsive pick transient + exponential decay) from sustained horn bleed (`> 35 ms` slow attack + flat sustain envelope).

## 11-Case Acoustic Benchmark Summary (`A–K`)

| Case | Study Profile | Primary Acoustic Challenge | Raw `lead.wav` | Raw `guitar.wav` | Refined `Lead-Tab` |
|---|---|---|---|---|---|
| **A** | Indie Rock (`8s` excerpt) | Out-of-phase stereo (`L ≈ -R`) + high bend (`G5`) | `2/21` pitch (`0/21` exact) | `13/21` pitch (`7/21` exact) | **`13/21` pitch (`7/21` exact, `+0.178` F1)** |
| **B** | Hard Rock (`8s` excerpt) | True Lead Rest (rhythm guitar riffing at `-27.2 dBFS`) | `0` extras | `28` extras | **`0` extras (`100%` rest accuracy)** |
| **C** | Dual-Guitar Alt-Rock (`8s` excerpt) | Two overlapping guitars (`Lead` dyads vs. `Rhythm` chords) | `40/48` pitch (`32/48` exact) | `41/48` pitch (`25/48` exact) | **`41/48` pitch (`32/48` exact, `0.692` F1)** |
| **D** | Punk Rock (`8s` excerpt) | Dense distorted punk chords + high double-stops | `11/43` pitch (`3/43` exact) | `11/43` pitch (`4/43` exact) | **`15/43` pitch (`5/43` exact, `+36%` recall)** |
| **E** | Classic Rock (`8s` excerpt) | Sound Razor Register Trap (`lead - rhythm = -12.9 dB`) | `1/8` pitch (`0/8` exact) | `6/8` pitch (`6/8` exact) | **`6/8` pitch (`6/8` exact, `0` pitch errors)** |
| **F** | Delayed Arpeggio (`8s` excerpt) | $\tau \approx 328\text{ ms}$ delay pedal + `B3/C4` bleed + frets `9–12` box | `38/41` pitch (`2/41` exact) | `40/41` pitch (`0/41` exact) | **`40/41` pitch (`37/41 = 90.2%` exact, `0.816` F1)** |
| **G** | Octave Riff Rock (`10s` excerpt) | Fast octave double-stops (`1:4 + 3:6`) + `60 ms` grid offset | — | `17/25` pitch @100ms (`12/25` exact) | **`17/25` pitch @100ms (`12/25` exact, fewer extras)** |
| **H** | Ska Upstrokes (`10s` excerpt) | Repeated ska `C#m` upstrokes (`3:6, 4:5, 5:4`) + mute chops | — | `16/16` pitched tones (`15/16` exact) | **`16/16` (`100%`) pitched tones, `15/16` (`93.8%`) exact** |
| **I** | Funk Riff + Horns (`10s` excerpt) | Repeated `E3` (`1:7`) + open `E2` (`0:0`) funk riff + horn bleed | — | `16/23` pitch (`16/23` exact) | **`16/23` pitch (`16/23` exact, `+0.175` Exact F1)** |
| **J** | Post-Punk Chorus (`10s` excerpt) | Low-register melody (`G2–Eb4`) at frets `6–10` + chorus octaves | — | `15/17` pitch (`8/17` exact, `0.314` F1) | **`15/17` pitch @50ms (`16/17` @100ms), `12/17` exact (`0.471` F1)** |
| **K** | Clean Solo Looper (`329s` study) | Demucs clean-guitar-to-vocals dropout + 2-bar looper + solo | `94` notes (legacy) | `1,084` raw notes (`12` pitch errs, `165` overlaps) | **`979` clean notes (`0` overlaps): `244` Loop (`39` shapes) + `733` Lead (`144` anchors)** |
