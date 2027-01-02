# Relight a photo

Move the light in a finished photo. Virtual lamps follow the shape of faces,
products and rooms, and they cast soft shadows.

```sh
bin/cw run image.effects.relight portrait.jpg -o lit/
```

On Windows use `bin\cw.cmd`. The result is a PNG of the same size, plus a
preview of where the new light falls.

## Place lamps

Each lamp is `x,y` as shares of the picture from the top left. `0.2,0.3` is
near the top left. Add distance, colour, strength and softness if you want:

```sh
bin/cw run image.effects.relight portrait.jpg \
  --lights "0.18,0.22,0.9,#FFD8A8,1.1,0.45 0.82,0.4,0.6,#A8C8FF,0.4,0.6" \
  --ambient 0.35 --shadow 0.6 -o lit/
```

Up to 8 lamps. `--ambient 1` with `--lights ""` leaves the picture as it is.
`--keep_colors false` lets a coloured lamp tint the photo. `--subject_only true`
relights the nearer subject and leaves the far background.

## Limits

- A flat scan, a solid colour or a picture with almost no shape is refused.
- More than 8 lamps is refused.
- Pictures smaller than 16 pixels on a side, or larger than 16 million pixels,
  are refused.
- Hair, glass and thin edges can pick up a little of the wrong light.
- The preview shows lamp light, not the original photo.
