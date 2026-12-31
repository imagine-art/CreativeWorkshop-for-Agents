# Add a progress bar with chapters

Draw a bar over a video that fills as it plays, with one part for each chapter and the name of the chapter being
played. Everything runs on your machine with FFmpeg.

## Run it

```bash
bin/cw run video.composite.progress-bar talk.mp4 -o with-bar.mp4
```

## Add chapters

Write one chapter per line, as in a YouTube description:

```text
0:00 Intro
0:40 The build
3:15 Result
```

```bash
bin/cw run video.composite.progress-bar talk.mp4 --chapters chapters.txt -o with-bar.mp4
```

The same file works with `video.timeline.chapters`, which adds chapters a player can jump to.

## The look

`--position top` moves the bar to the top, `--color "#00C2A8"` and `--track_color "#000000"` set the colours,
`--thickness 0.02` makes it taller and `--show_titles false` leaves out the names.

## Limits

The bar becomes part of the picture, so the video is encoded again and an HDR video comes out in ordinary colours.
Subtitle tracks are not kept. Long chapter names are made smaller to fit.
