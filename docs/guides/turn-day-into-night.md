# Turn day into night

Film or generate the shot in daylight, then move it to dusk, moonlight or deep
night. The sky gets dark, colors fade the way they do for our eyes at night, and
lamps you place light up what is around them.

```sh
bin/cw run video.color.day-for-night street.mp4 --time moonlight -o night/
```

On Windows use `bin\cw.cmd`. The result is an MP4 with the same size, length,
frame rate and sound.

| `--time` | Look |
|---|---|
| `dusk` | the blue light just after sunset |
| `moonlight` | a clear night (default) |
| `deep-night` | little to see except around lamps |

`--strength 0.6` stops part of the way from day to night.

## Turn on lamps and windows

Say where each one is, as shares of the picture from the top left. `0.5,0.3` is
in the middle and a third of the way down:

```sh
bin/cw run video.color.day-for-night street.mp4 \
  --lights "0.21,0.34 0.62,0.48,0.04x0.09,#FFD080" -o night/
```

The first is a round lamp. The second is a window, 4% of the picture wide and 9%
of it high, with its own color. They follow the scene when the camera moves. If a
lamp is not in view at the start, place it at a later moment with `--lights_at 2.5`.

## Help it find the sky

The sky is found by itself. If a bright wall, pavement or backdrop turns dark
blue, there is no sky in the shot and you can say so with `--sky none`. If only
part of the top is sky, give the box it is in: `--sky 0,0,0.6,0.5`.

## Limits

- One shot at a time, up to 60 seconds. A video with a cut is refused.
- A smooth or blurred bright background at the top of the picture looks like sky
  to it, and so can skin or walls of the same color. Use `--sky none` there.
- Small gaps deep inside a tree can stay lighter than the sky around it.
- Sunlit clouds near the horizon can stay a little pale.
- Hard shadows from the sun stay. An overcast shot looks the most like night.
- Lamps light surfaces by their distance in the picture. They cast no shadows
  and can shine on something that is really far behind them.
- A lamp on something that moves by itself, or that something walks in front of,
  can be lost. Then the job stops and says where.
- It is slow: a 3-second 1080p clip took about 30 seconds on an 8-thread
  computer, and 35 with two lamps.
