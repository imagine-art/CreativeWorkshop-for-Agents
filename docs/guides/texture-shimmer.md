# Calm shimmering texture

Use this when hair, grass, fabric, brick or skin seems to boil: the shot is fine, but its smallest detail is redrawn in every frame. This is common in generated and restyled video.

```sh
bin/cw run video.restore.texture-shimmer conformance/fixtures/video/shimmer-texture.mkv -o calmer/
```

The tool follows each part of the picture through the frames before and after it and averages only the fine detail. Light, colour and large shapes always come from the frame itself. Where a match looks doubtful, such as at the outline of something moving, across a cut or outside the picture, the detail is left alone.

## What to expect

The example is a made-up texture that slides by one pixel a frame while its grain flickers. Between neighbouring frames, lined up by that known movement, the average colour difference is:

| | Difference, out of 255 |
|---|---|
| Example as supplied | 16.00 |
| After `video.restore.texture-shimmer` | 3.38 |
| After `video.restore.clean-up --noise 1 --comb-lines keep` | 14.54 |

Real footage improves less than this, because it holds less shimmer and moves in less regular ways. `video.restore.clean-up` is still the one to use for grain, blocks and comb lines.

## Settings

- `--strength 0.5` removes about half of the shimmer. `0` leaves the pictures as they are.
- `--nearby-frames 3` compares three frames on each side. It is calmer, slower and slightly softer. `1` is the fastest and sharpest.
- `--largest-change 8` limits how far any colour value may move. Lower it if strong detail, such as sparkle on water, should stay.

The report says how many frames changed and by how much on average. `poorly_matched_frames` counts frames with a neighbour that hardly matched. A few are normal at a cut. Many mean the shot moves too fast for the tool to help much.

## Limits

- It takes 5 to 1,800 frames at a steady rate, up to 30 seconds, at least 32 pixels on each side and at most 4,194,304 pixels in total.
- It calms fine detail only. Flickering light, wobbling shapes and patches larger than a few pixels remain.
- Real detail that changes in every frame, such as rain or sparks, can be softened.
