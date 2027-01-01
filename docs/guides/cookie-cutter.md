# Turn a drawing into a cookie cutter

```sh
bin/cw run vector.convert.cookie-cutter cat.svg --size 80 -o cat.stl
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

The file holds a cutter and a stamp, side by side and ready to print without
supports. Both are mirrored on purpose: they are used upside down, so the cookie
reads the right way round, letters included.

- `size` is the longest side of the cookie. With 80 mm or more, small details
  have room.
- `border` leaves dough around the drawing. It also joins letters that stand
  apart, because a cutter needs one closed line.
- `stamp`: `lines` presses in the outline of every shape. `shapes` presses in
  everything drawn on top of another colour, which suits bold logos. `none` makes
  only the cutter.
- `edge` is the thickness of the cutting edge. Set it to the line width of the
  printer, often 0.4 or 0.5 mm.
- For a photo or a PNG, trace it first:
  `bin/cw run image.vectorize.trace logo.png -o logo.svg`.

To look at it before printing, make a picture:

```sh
bin/cw run vector.convert.cookie-cutter cat.svg --format glb -o cat.glb
bin/cw run 3d.render.still cat.glb -o cat.png
```

To use it, roll the dough 4 to 6 mm thick, cut with the thin edge down, lift the
cutter and press the stamp in with its lines down. Flour on both helps.

Printed layers have small grooves that hold dough. Use filament sold as safe for
food, wash by hand right after use, and keep the cutter for a few uses only. Most
printed plastics get soft in a dishwasher or an oven.
