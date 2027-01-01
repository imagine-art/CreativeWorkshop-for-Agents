# Make a moving background

`video.generate.background` makes a calm video in your colours, to put behind words, a quote, a podcast, a stream or a slide. It repeats without a
visible seam, so a loop of ten seconds can run for an hour. Everything runs on your computer.

Write the colours in a file such as `brand.palette`:

```json
{"colors": ["#0b1026", "#5b2a86", "#f26b8a", "#ffc271"]}
```

```bash
bin/cw run video.generate.background brand.palette -o flow.mp4
bin/cw run video.generate.background brand.palette --style lights --dim 0.3 -o lights.mp4
bin/cw run video.generate.background brand.palette --style waves --width 1080 --height 1920 --seconds 15 -o story.mp4
```

`color.palette.harmony` makes such a file from one colour, and `color.palette.convert-format` from the palettes of other programs.

| Style | What it shows | What the colours do |
|---|---|---|
| `flow` | soft clouds of colour that flow into each other | all of them are mixed |
| `waves` | hills of water, one behind the other | from the first at the top to the last at the bottom |
| `lights` | discs of light out of focus that rise and glow | the first is the ground, the others are lights |
| `network` | points that wander, with lines between close ones | ground, lines, points; more colours are not used |
| `contours` | the lines of a map of hills that slowly change | the first is the ground, the others go from low to high |

- **One colour** is enough: `flow` and `waves` mix it with a lighter or darker tone of itself, and the others draw on it in a lighter tone, black or white.
- **Another picture:** change `seed`. The same number always gives the same video.
- **Calmer:** lower `movement`, or make the loop longer with `seconds`.
- **Words in front:** `dim` makes everything darker, and `amount` 0.2 leaves more empty space.
- **Longer than one loop:** set your player or editor to repeat it, or join two copies with `video.timeline.concat`.
- **As a GIF:** `video.format.to-animation`.

## Limits

- The video has no sound.
- Ten seconds in full HD take about a minute.
- `grain` keeps soft blends free of stripes. With 0 you may see some in dark colours.
