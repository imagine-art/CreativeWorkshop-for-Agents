# Add motion blur to a video

Animation, game footage, and clips filmed in bright sun often have no blur on
moving things, so movement looks jerky. This adds the blur a film camera would
have left.

```sh
bin/cw run video.effects.motion-blur clip.mp4 -o blurred/
```

On Windows use `bin\cw.cmd`. The result is an MP4 with the same size, frame
rate, and sound. Things that move are blurred along their path. Things that
stand still stay sharp, and nothing is blurred across a cut.

`--shutter` sets how much, in degrees like a film camera:

| Value | Look |
|---|---|
| 90 | crisp, for action |
| 180 | the usual film look (default) |
| 360 | long, soft trails |

## Limits

- It follows movement from frame to frame. Something that jumps too far between
  two frames, or turns fast, such as a wheel, is blurred less or in the wrong
  direction.
- Footage that already has motion blur gets more of it.
- In a video with repeated frames, the blur can come and go. Remove the
  repeats first.
- It is slow: a 3-second 1080p clip of 90 frames took about a minute and a half
  on an 8-thread computer.
