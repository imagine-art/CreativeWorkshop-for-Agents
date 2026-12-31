# Repair clipped audio

When a recording is too loud, the tops of its waves are cut off flat. That is
the crackle you hear in shouted words and loud music. This draws the missing
tops again.

```sh
bin/cw run audio.restore.declip loud.wav -o repaired/
```

On Windows use `bin\cw.cmd`. The folder gets a 24-bit WAV and a JSON report.
Sound that was not cut stays the same. The new peaks are taller than the old
limit, so the whole file is turned down once, by `gain_db` in the report. Use
`audio.master.normalize` afterwards if you need a set loudness.

If the report says `rebuilt_samples: 0`, no flat peaks were found. MP3 and AAC
blur the flat tops. Look at the level where the waveform stops, and name a
level just below it:

```sh
bin/cw run audio.restore.declip loud.mp3 -o repaired/ --limit -1.5
```

To check a recording first, see [Find possible clipping](check-audio-clipping.md).

## Limits

- It estimates the missing sound. The more was cut, the less exact it gets, and
  above 30 percent it is refused.
- It repairs hard clipping. Distortion from a guitar amplifier, tape or a
  limiter has a different shape.
- Synthetic sounds with flat tops, such as a square wave, look clipped.

The method is the analysis version of SPADE (Kitic, Bertin and Gribonval, 2015).
