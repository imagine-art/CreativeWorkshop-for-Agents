# Find the chords of a song

```sh
bin/cw run audio.analyze.chords song.mp3 -o chords/
bin/cw run audio.analyze.chords jazz.wav --sevenths true -o chords/
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

The folder holds two files. `chords.txt` is for playing along:

```text
 0:00.0 C        0:02.0 G        0:04.0 Am       0:06.0 F
```

`chords.json` has the same with the end, the root and the notes of each chord,
for lyric videos, lights or a chord chart. It also lists how long each chord
sounds in total, so the ones to practise first are on top.

- By default every chord is major or minor. With `sevenths` it also tells G7,
  Cmaj7 and Am7 apart.
- `none` marks pauses, drum breaks, single notes and places where no chord fits.
  A chord counts when its root, third and fifth all sound, so a melody without
  accompaniment, a bare fifth or a voice gives no chords.
- Too many changes? Raise `shortest` to about 1. Quick changes missing? Lower it
  to 0.25.
- Distorted guitars, bass solos and songs tuned between two keys are harder. If
  a song is mixed densely, take its instrumental from `audio.separate.vocals`.

Chords are named as chord sheets usually write them: C#, Eb, F#, Ab and Bb.
For the key of the whole song, use `audio.analyze.key`.
