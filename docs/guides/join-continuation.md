# Join a generated continuation

Use this when the second clip picks up where the first one ended. Pass the
continuation with `--following` and use an output directory to get the MP4 and
its JSON report together.

```powershell
bin\cw.cmd run video.timeline.join-continuation conformance/fixtures/video/continuation-first.mp4 --following conformance/fixtures/video/continuation-following.mp4 -o joined
```

In this synthetic example, the 18-frame first clip and 29-frame continuation
share 5 frames. At 30 fps the join is at 0.600 seconds and the output has 42
frames. The mean RGB channel step measured on motion-aligned pixels fell from
8.97 to 0.03 on a 0–255 scale. No pause frames were removed. On an Intel Core
i5-10300H running Windows, the provider step took 1.5 seconds for this
160 × 96 example. Two 1920 × 1080 clips with 120 pictures in all took 6.7
seconds, about 18 output frames per second.

- Detection looks for up to 24 repeated frames by default. Increase
  `--max-overlap` to at most 60, or set `--overlap` to the known count for a
  still or ambiguous shot. Zero means the clips meet without shared frames.
- A quiet shot works when something in it moves, such as a speaker in front of
  a still camera. A shot where nothing moves is refused whatever the search
  length, because every count fits equally well. Set `--overlap` for it. When two or three neighboring counts fit equally well,
  the smallest is used and the report says so.
- `--match-color` controls the strength and `--settle` controls the fade back
  to the continuation's original color, from 0 to 10 seconds. A settle time
  of 0 leaves the color alone. Per-channel
  gain is limited to 0.7–1.4 and offset to ±40. Check the report for clipping
  of either parameter.
- Motion smoothing can remove up to six original pictures from the first
  twelve pictures after the overlap. Use `--smooth-motion false` to retain
  that pause. The reported speeds are in analysis pixels per frame on a
  192 × 192 image, averaged over the parts that move.
- `--sound both` applies a 40 ms equal-power crossfade. The tail of the first
  clip supplies the outgoing side of the fade. Use `first`, `second` or
  `none` to choose a different audio treatment. The output uses AAC stereo
  when it carries sound.
- Export opaque SDR clips at a constant frame rate. The display aspect ratios
  must be within 1% and the frame rates within 0.1%. Frame times up to half a
  frame off are made even, and the report says so. The first clip needs
  even upright dimensions for H.264 with 4:2:0 chroma. Keep at least three
  pictures per clip after trimming.
