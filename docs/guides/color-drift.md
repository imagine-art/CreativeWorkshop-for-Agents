# Remove colour drift from a shot

Long or extended AI clips often get hazier, darker or warmer as they play. One
grade cannot fix that, because the change grows from frame to frame. Choose a
moment with the look you want and the rest of the shot is brought back to it.

```sh
bin/cw run video.restore.color-drift shot.mp4 -o corrected/ --anchor 0 --strength 1
```

`--anchor` is a time in seconds. `--strength 0.5` removes half of the drift.

The same points of the scene are followed from frame to frame, so the camera
may move slowly and people may walk through. Things that do not fit the common
change, such as a new bright object, count for less.

The report gives `largest_drift` in grey levels (0 to 255) and
`minimum_agreement`, the smallest share of the picture that agreed. Check the
result by eye when the agreement is below 0.5.

## Limits

- One shot at a steady frame rate, up to 60 seconds and 1,800 frames. A cut, a
  sudden light change or a picture that changes too fast is refused, with the
  first frame where it happened.
- A slow light change that you wanted, such as a sunset, is removed too.
- One correction is used for the whole picture. Drift in only one corner stays.
- Detail that was lost in pure black or white does not come back.
- The result is an MP4 with the first audio track. Odd sizes grow by one pixel.
