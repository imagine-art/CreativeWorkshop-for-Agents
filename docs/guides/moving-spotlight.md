# Guide the eye with a moving spotlight

Use this local FFmpeg edit to draw attention to a moving label. Try it from the repository root with the sign fixture.

```sh
bin/cw run video.color.spotlight conformance/fixtures/video/sign.mp4 --start 0 --end 1.5 --x 0.22 --y 0.51 --to_x 0.78 --strength 0.48 --radius_x 0.22 --radius_y 0.38 --softness 0.9 --fade 0.25 -o lit.mp4
```

Compare the two clips at 0.75 seconds. The center of the oval should be halfway across the frame. The corners should look unchanged apart from compression. At the start the effect is invisible, and it fades out over the final quarter second.

- Set the center and radii as fractions of width and height, measured from the top left. Omit both destination coordinates for a stationary mask. Motion follows a straight line with no subject tracking.
- Use negative strength to darken a distraction. A strength of -0.5 moves the center halfway toward black at full effect. Set softness to zero for a hard boundary.
- The end time is exclusive. Choose an interval in which at least one picture starts. Each fade lasts at most half the interval.

Use SDR input. The video is re-encoded. The first audio stream is copied if AAC or encoded to AAC otherwise. Additional streams and subtitles are omitted.
