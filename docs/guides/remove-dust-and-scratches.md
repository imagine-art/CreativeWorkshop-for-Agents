# Clean a dusty scan

```sh
bin/cw run image.restore.dust-scratches scan.jpg -o clean.png
bin/cw run image.restore.dust-scratches slide.tif --defects light --size 15 -o clean.png
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

This finds marks that are thin and stand out from their surroundings, and fills
only those. A second output, `mask`, shows every pixel that changed. Look at it
before you keep the result.

- **Marks stay behind:** try increasing `size` or `sensitivity` a little, then
  check the mask. A scratch narrower than `size` can still be missed, especially
  if it looks like a line in the picture.
- **Real details vanish** (stars, glints, freckles, thin wires): lower
  `sensitivity`, or lower `size`. `--defects light` leaves dark details alone.
- **In busy places** (grass, hair, gravel, fabric) much of the dust stays. The
  tool prefers leaving a speck to damaging the picture.
- A long mark is taken only when it is a fairly straight thin line on a calm
  background. A scratch that crosses texture or edges, and a curly hair, stay.

It cannot tell dust from a real small mark that stands alone, such as a star, a
glint in an eye, the pupil of a very small face
or the dot of an i. Check the faces in the mask. Do not use it on documents or drawings.
Large tears, stains and folds are wider than the search and stay.
