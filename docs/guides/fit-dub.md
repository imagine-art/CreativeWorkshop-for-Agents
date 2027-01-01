# Fit a dub to its subtitles

A translated line is rarely as long as the original. `audio.edit.fit-dub` takes the new voice and the subtitles it was
made from, and puts every line where its subtitle starts. No line runs into the next one, and the pitch of the voice
stays the same.

```bash
bin/cw run audio.edit.fit-dub spanish.srt --speech spanish.wav -o dub/
bin/cw run audio.edit.fit-dub spanish.srt --speech spanish.wav --background music-and-noises.wav -o dub/
bin/cw run audio.edit.fit-dub spanish.srt --speech spanish.wav --line-files retakes.zip -o dub/
```

The folder holds the finished voice as a WAV file and a report with every line.

- A line that is too long first goes on into the pause after its subtitle. Only when that is not enough is it spoken
  faster, up to `--maximum-speed` (1.25). With `--no-borrow-pauses` it ends with its subtitle.
- A line that still does not fit stops the work. The message names the line, the speed it would need and about how many
  characters to cut from its text.
- `--minimum-speed 0.9` also slows short lines down, so that they last about as long as their subtitles.
- `--background` puts the voice over the music and noises of the scene, which go down by `--duck` decibels (12) while
  somebody speaks. To get them from the original sound, use
  `audio.separate.vocals` with `--keep instrumental`.
- Cues such as `[door slams]` or `♪` are not expected in the recording.

## What it needs

Subtitles as SRT, VTT or ASS in the language of the voice, and one recording that speaks all lines in order. The
recording is cut at its pauses, so leave a clear pause after every line, longer than the pauses inside a line; half a
second is good. With pauses of only 0.2 seconds, some lines were cut at the wrong place in our trials. Noise or music
under the voice hides the pauses, so give those separately as `--background`.

Instead of one recording, `--line-files` takes a ZIP with one sound file per line, named after the number of its
subtitle, such as `12.wav` or `line-12.wav`, with no other number in the name. The number is the one written above the
times in the subtitle file; where those are missing or used twice, it is the place of the line in the file. Then
nothing has to be found. Next to a recording, these files replace single lines.

`report.json` lists every line with its start, end and speed, and where in the recording it was found. Listen to the
lines in `lines_to_check` first: there, another cut would have fitted the text almost as well. Words are not
recognised, so a line that was left out of the recording or spoken twice is not noticed as such.
