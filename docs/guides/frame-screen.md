# Polish a screen recording

Put a raw screen recording on a gradient background with rounded corners and a shadow, and zoom in smoothly on the
moments you choose. Everything runs on your machine with FFmpeg.

## Run it

```bash
bin/cw run video.effects.frame-screen recording.mp4 -o polished.mp4
```

## Zoom in

Give each zoom the second it starts (`at`) and the point to look at. `x` and `y` are shares of the recording:
`0, 0` is its top left corner and `1, 1` its bottom right.

```bash
bin/cw run video.effects.frame-screen recording.mp4 \
  --zooms '[{"at":2,"duration":3,"x":0.8,"y":0.2},{"at":7,"x":0.3,"y":0.7,"zoom":2.5}]' -o polished.mp4
```

A zoom that starts before the one before it has ended moves straight across to its point.

## The look

`--background "#0f172a,#334155"` sets the colours (one colour gives a plain background), `--padding`,
`--corner_radius` and `--shadow` shape the frame, and `--width 1080 --height 1920` makes a vertical video.

## Limits

- The mouse pointer is not followed; you say where to look.
- A zoom is as sharp as the recording: record at a higher resolution than the video you make for crisp text.
- Zoomed videos take longer to make, because every frame is redrawn.
