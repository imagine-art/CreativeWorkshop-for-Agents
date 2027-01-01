# Correct vocal and melody pitch

Snap off-key singing or monophonic melody notes to a target musical scale while
preserving timing, silence, unvoiced consonants, and natural vocal expression.

```sh
# Auto-detect the key and apply natural vocal pitch correction
bin/cw run audio.pitch.correct vocal.wav -o tuned/

# Snap to A minor with a hard instant auto-tune effect and FLAC output
bin/cw run audio.pitch.correct vocal.wav --key A --scale minor --strength 100 --retune-speed 0 --preserve-vibrato false --format flac -o tuned/

# Snap to a custom set of notes
bin/cw run audio.pitch.correct melody.wav --scale custom --notes "C,D,E,G,A" --strength 90 -o tuned/
```

## Options

- `--key` and `--scale`: choose a root note and scale (`major`, `minor`, `chromatic`, `pentatonic-major`, `pentatonic-minor`, `dorian`, `mixolydian`, `harmonic-minor`, `blues`, or `custom` with `--notes`). Leave both on `auto` to detect the key automatically.
- `--strength`: correction amount from `0` (bypass) to `100` (full snap).
- `--retune-speed`: transition smoothing from `0` (instant robotic snap) to `100` (slow natural glide).
- `--preserve-vibrato`: keep 4 to 8 Hz vibrato modulation riding over the corrected pitch.
- `--preserve-formants`: keep the vocal spectral envelope steady to avoid chipmunk or deep-voice shifts.

## Limitations

- Works best on solo vocals and monophonic instruments; polyphonic chords or heavy background noise trigger a warning in `pitch-report.json`.
- Silent or unvoiced recordings are returned unchanged with a warning.
