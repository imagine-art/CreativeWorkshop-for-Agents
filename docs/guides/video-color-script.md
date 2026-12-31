# See the colours of a film over time

`video.analyze.color-script` draws a colour script: a strip in which every shot is a block, as wide as the shot is long, filled with its main colours in proportion. One look shows where a film turns from warm to cold, and which shot does not match its neighbours. That is useful for AI films, where each clip can come out with its own grade.

```bash
bin/cw run video.analyze.color-script film.mp4 --colors_per_shot 4 -o film-colors.zip
```

The ZIP holds `color-script.png` and `color-script.json`. The data has for every block:

- `start` and `end` in seconds from the first picture
- `colors`: the `hex` value and `share` of each main colour, the largest first
- `brightness` and `saturation` from 0 to 1
- `warmth` from -1 (blue) to 1 (red)

## Settings

| Setting | Default | What it does |
| --- | --- | --- |
| `colors_per_shot` | `3` | Most colours for each shot, 1 to 6. A plain shot gets fewer. |
| `by` | `shot` | `interval` makes blocks of equal length, for one long take or a slow colour change. |
| `threshold` | `10` | How large a change starts a new shot, as in `video.analyze.detect-scenes`. |
| `interval` | `1` | Seconds per block with `by: interval`. |
| `width`, `height` | `1600`, `240` | Size of the strip in pixels. |
| `labels` | `true` | Start times under the blocks, wherever there is room. |

To bring a shot closer to the others, use `video.color.match-look`. For the colours of one picture, use `image.analyze.palette`.
