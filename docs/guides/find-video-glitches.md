# Find sudden glitches in a video

Generated clips can look fine until you go through them frame by frame: a cup
appears on a table, a sign changes its letters, a patch flashes once. This finds
such moments and shows where they are.

```sh
bin/cw run video.analyze.temporal-glitches clip.mp4 -o check/
```

On Windows use `bin\cw.cmd`. You get a JSON report, and a PNG with the 12 worst
findings, each before, during and after.

| `kind` | What happened |
|---|---|
| `appears`, `vanishes` | something is suddenly there, or gone |
| `changes` | a part looks different at once, for example another shape or color |
| `flash` | a change that is undone within 6 frames |
| `jump` | a part moves in a way that does not fit the frames around it |
| `cut` | the whole picture changes; only with `--ignore_cuts false` |

`time`, `frame` and `box` say when and where. `severity` goes from 1 to 100 by
size, contrast and duration. It puts findings in order and is not a probability.

For fainter glitches use `--sensitivity 0.8`. If too much is reported, try
`--sensitivity 0.3` or a larger `--minimum_area`, such as 0.01.

## Limits

- It finds sudden visual changes. It does not tell whether a video was made by AI,
  and an empty report does not prove that a clip is good.
- Captions, lightning, camera flashes and flames also change suddenly, so they can
  be reported. Look at the overview before you throw a clip away.
- Slow changes are not found, such as a face that drifts into another one. Neither
  is flicker that goes on for many frames.
- A glitch inside something that moves fast can be missed.
- A cut between two very similar pictures can be reported as a change.
- It takes a little longer than the clip: about 16 seconds for 10 seconds of 1080p
  at 24 frames a second, on an 8-thread computer that was also doing other work.
