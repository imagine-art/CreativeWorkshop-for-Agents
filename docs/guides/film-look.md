# Make a video look like film

AI and phone video is often too clean. This gives it the colours, grain, and
small faults of film.

```sh
bin/cw run video.color.film-stock clip.mp4 -o film/ --stock warm-daylight
```

On Windows use `bin\cw.cmd`. The result is an MP4 with the same size, length,
and sound.

| Stock | Look |
|---|---|
| `warm-daylight` | golden highlights, soft contrast (default) |
| `cool-night` | blue shadows, clean highlights |
| `faded-print` | an old print: grey blacks, muted colour |
| `vivid-slide` | strong colour and contrast |
| `black-and-white` | silver black and white |

Every part has its own setting, and 0 turns it off:

- `--grain` and `--grain-size`: grain that changes in every frame. It is
  strongest in the darker middle tones and absent from pure black and white.
- `--glow`: a red edge around windows, lamps, and the sun. It only falls outside
  the bright place, so an evenly bright wall or sky keeps its colour.
- `--gate-movement`: the picture wanders slightly. It is enlarged by at most two
  percent to hide the edges.
- `--dust`: specks and hairs, off unless you ask.
- `--strength`: how much of the colour and contrast to use.

An old home movie:

```sh
bin/cw run video.color.film-stock clip.mp4 -o film/ --stock faded-print \
  --grain 1 --grain-size 2.5 --gate-movement 2 --dust 1.5
```

The same `--seed` repeats the same grain and dust.

## Good to know

- Do this last. Resizing or compressing a video again blurs its grain.
- Grain makes the file bigger.
- The stocks are looks made for this tool, not measurements of film brands.
- HDR video is refused. Export it as standard range first.
