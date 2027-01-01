# Give a logo a sticker border or a cut line

```sh
bin/cw run vector.path.offset logo.svg --distance 6 -o sticker.svg
bin/cw run vector.path.offset logo.svg --distance 6 --show line --color "#ff00ff" -o cut-line.svg
bin/cw run vector.path.offset letters.svg --apply each-shape --distance 0.4 -o bolder.svg
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

- The first makes the white border of a die-cut sticker. Holes are covered, so
  the O does not get a hole in its middle. Turn `fill_holes` off to keep them.
- The second draws only a line around the drawing, for a cutting plotter. Use the
  colour your print shop asks for. Set `keep_drawing` to false to get the line
  alone.
- The third makes every shape a little larger in its own colour. A negative
  `distance` makes them smaller, for example to leave room for glue or paint.

`distance` is in the units of the drawing. If an SVG is 100 units wide and is
printed 50 mm wide, 6 units are 3 mm.

The border follows what is visible: lines with their width, clipped parts only
as far as they show. Parts that stand apart get a border each, and it joins when
the distance is large enough. For a sticker in one piece, raise `distance` until
it does.

Shapes thinner than twice the distance vanish when you shrink them. The result
counts them as `vanished`.
