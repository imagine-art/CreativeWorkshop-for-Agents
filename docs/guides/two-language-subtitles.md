# Show subtitles in two languages at once

For people who learn a language, or a family that does not share one:

```sh
bin/cw run video.subtitle.combine-languages english.srt --second spanish.srt -o both.srt
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

Each caption then has both languages, one line each:

```
2
00:00:03,200 --> 00:00:05,000
Did you sleep well,
¿Dormiste bien o fue otra vez la lluvia?
```

The first file decides the times. The two may split sentences in different places:
a long sentence of the second language stays while the first shows its parts, and
several short ones stand together. No words of either file are lost.

| Setting | Default | What it changes |
| --- | --- | --- |
| `second_place` | `below` | `above` puts the second language on top. |
| `second_italic` | off | Sets the second language in italics. |
| `format` | `srt` | `vtt` for websites, `ass` for players that style text. |

SRT, WebVTT and ASS files go in, and the two may differ. If fewer than half of the
captions meet, the files belong to different cuts of the video or one runs late.
The run stops then; `video.subtitle.sync` moves a file onto the sound.

Put the result into the video as a track with `video.subtitle.add-track`. To draw
both languages into the picture, give each its own place instead, because
`video.subtitle.burn-in` writes the lines of a caption as one text:

```sh
bin/cw run video.subtitle.burn-in talk.mp4 --subtitle english.srt -o one.mp4
bin/cw run video.subtitle.burn-in one.mp4 --subtitle spanish.srt --position top -o both.mp4
```
