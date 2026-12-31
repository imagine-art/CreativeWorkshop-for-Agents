# Turn a video into a kaleidoscope

`video.effects.kaleidoscope` folds a video into a ring of mirrored segments, or mirrors one side of it onto the rest. Slow footage of water, smoke, lights, flowers or dancers becomes a pattern for a music clip or a screen behind a DJ.

```bash
bin/cw run video.effects.kaleidoscope smoke.mp4 --segments 12 --spin 20 -o pattern.mp4
bin/cw run video.effects.kaleidoscope street.mp4 --mode mirror-left -o mirror.mp4
```

Size, length, sound and subtitles stay as they are.

| Mode | What it does |
| --- | --- |
| `kaleidoscope` | Repeats one slice of the picture around the centre. Every slice is mirrored in itself, so there are no seams with any number of segments. |
| `mirror-left`, `mirror-right` | Shows the left or the right side on both sides. |
| `mirror-top`, `mirror-bottom` | Shows the top or the bottom on both halves. |
| `quad` | Shows the top left quarter in all four corners. |
| `diagonal` | Mirrors the upper right half along the diagonal through the centre. |

## Settings

| Setting | Default | What it does |
| --- | --- | --- |
| `mode` | `kaleidoscope` | See above. |
| `segments` | `8` | How many times the pattern repeats, 2 to 24. Only for `kaleidoscope`. |
| `angle` | `0` | Degrees to turn the picture under the mirrors. It chooses which part of it you see. |
| `spin` | `0` | Degrees per second that it keeps turning. The mirrors stand still, so the pattern flows in and out of itself. |
| `center_x`, `center_y` | `0.5` | Centre of the pattern, or the place of the mirror. |

The slice starts at the centre and points to the right. If the interesting part is elsewhere, turn it with `angle` or move the centre. Where the pattern needs more picture than there is, the edges are mirrored. The longest side can be 4096 pixels. To mirror a whole video once, use `video.transform.rotate`.
