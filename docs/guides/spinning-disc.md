# Animation discs

`video.convert.spinning-disc` puts a short movement on a disc you can print and spin.

```bash
bin/cw run video.convert.spinning-disc wave.mp4 -o disc.png --set length=1.5
```

Print at actual size, glue it to card, cut out the disc and the slits, and push a pin through the middle.
Stand behind the disc with its printed side facing a mirror, spin it clockwise as you see it, and look through the slits
at the mirror. To film the printed side directly, spin it counterclockwise as the camera sees it. The other way round,
the movement plays backward.

## Settings worth knowing

- `start` and `length`: pick one loop of the movement; the best result ends where it began.
- `frames`: more is smoother, but each picture gets smaller.

## Limits

- Each picture is the centre square of the video frame.
- The effect needs slits and a mirror, or a camera; a spinning disc seen directly only blurs.
- Sound is ignored.
