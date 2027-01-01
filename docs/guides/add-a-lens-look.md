# Give a video the look of a real lens

Generated, animated and phone clips are often too clean: sharp into every
corner, with lights that never flare. This adds what a camera lens would have
done. Use the same settings on every shot and they look filmed with one lens.

```sh
bin/cw run video.effects.lens-look clip.mp4 --lens anamorphic -o filmed/
```

On Windows use `bin\cw.cmd`. The result is an MP4 with the same size, frame
rate and sound.

| `--lens` | Look |
|---|---|
| `anamorphic` | long blue flares across the picture, gently bent edges (default) |
| `vintage` | soft, dark corners and a warm glow around lights |
| `wide` | straight lines bend clearly, like an action camera |
| `modern` | only slightly different from no lens |

`--strength` changes the whole look: 0.5 is half, 2 is double. `--bend 0` keeps
straight lines straight, which helps with text and buildings. `--flares 0` turns
the flares off, and `--flare_color "#FF8040"` changes their color.

## Limits

- Only small, nearly white areas flare. A bright sky or a white wall does not,
  but a small white sign can.
- Bending the picture hides a little of what is at its edges.
- It does not know what is near or far, so it cannot blur the background.
- It is slow: a 3-second 1080p clip of 90 frames took about 40 seconds on an
  8-thread computer that was also doing other work.
