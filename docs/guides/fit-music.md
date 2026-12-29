# Fit music to a length

`audio.edit.fit-length` makes a song or a piece of background music as long as you need it, such as the length of a
video. The music is not simply cut off or squeezed: a part is left out or played again, the joins sit on the beat, and
the song's own ending comes at the end.

```bash
bin/cw run audio.edit.fit-length song.mp3 --length 30 -o ad-music/
bin/cw run audio.edit.fit-length song.mp3 --length 240 -o longer/
bin/cw run audio.edit.fit-length song.mp3 --length 45 --keep-start 12 -o with-intro/
```

The folder holds the music as a WAV file and a report of the joins.

- The result has exactly the length you ask for. What is left after the last whole beat is made up by a change of speed
  of at most 1 percent, a sixth of a semitone, and if needed by up to 1.5 seconds of quiet after the ending.
- `--ending fade` turns the music down over the last 3 seconds instead of using its own ending. It works for any
  length shorter than the music, and more often than the song's own ending when the music should become longer.
- `--keep-start` and `--keep-end` protect an intro or a finale. To protect the finale, use `--ending song`.

To get the length of a video, run `bin/cw run media.probe.info clip.mp4`. Then put the music under it with
`video.audio.mix-in` or `video.audio.replace`.

## What it needs

Up to 15 minutes of music with a beat and with parts that return. Pop, electronic and background music usually have
plenty of places to join. Where no join would sound smooth, it stops and names the nearest lengths that work, because
a join that everybody hears is worse than another length. Speech has no such places; use `audio.edit.trim` for it.

`report.json` lists every join: when it is heard, where it leaves the original and where it continues. `smoothness`
runs up to 1, for a place where the music around both sides is the same. Listen to the joins with the lowest values
first. A singer's sentence can be cut in the middle, as words are not recognised.
