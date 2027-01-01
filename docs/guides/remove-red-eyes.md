# Remove red eyes from a flash photo

```sh
bin/cw run image.restore.red-eye party.jpg -o party-fixed.png
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

This finds the faces, looks for a red pupil in each eye and makes it dark again.
The glint in the eye, the iris, the skin and the rest of the photo stay as they
are. When no red eyes are found the photo comes out unchanged, and the answer
says so.

## When an eye is missed

A face from the side, a very close one, a head tilted far over or a pet is often
not found. Point at the red pupils yourself, in pixels from the top left:

```sh
bin/cw run image.restore.red-eye cat.jpg --eyes "285,409;605,437" -o cat-fixed.png
```

- Parts of the photo work too: `0.34,0.49` is 34% from the left and 49% down.
- The point only has to be on the pupil. If too much or too little is taken,
  give `size`: how far around the point to look, as a part of the shorter side.
- With `eyes`, only those places are corrected.

## Good to know

- `strength 0.6` leaves a little of the red.
- White, yellow or green eyes, common in pets, are not red and are not changed.
  In a person, a white or yellow glow that keeps coming back in photos is worth
  showing to a doctor.
- Now and then a red mark right at an eye, such as a stye, is taken for a pupil,
  most of all in a photo with strong orange light or colours. If that happens,
  name the real pupils with `eyes`.
- Red contact lenses and the red eyes of some animals look much the same as red
  eye. Check the result when a photo has them.
- The `eyes` in the answer list the place and size of every pupil that was
  corrected.
