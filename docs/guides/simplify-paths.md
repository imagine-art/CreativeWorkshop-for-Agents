# Clean up a traced drawing

A traced logo often has thousands of points. It is slow, its curves have bumps,
and nobody can edit it. This draws the outlines again with smooth curves and a
handful of points.

```sh
bin/cw run vector.path.simplify traced.svg -o clean.svg
bin/cw run vector.path.simplify rough-scan.svg --tolerance 0.6 --corner 60 -o clean.svg
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

- `tolerance` says how far an outline may move, in percent of the size of the
  drawing. With 0.2, that is one pixel in a drawing 500 pixels across. Raise it
  when bumps stay, lower it when details are lost.
- `corner` tells corners from curves. Sharp corners stay sharp. Raise it when
  the steps of a bad trace are taken for corners, lower it when soft corners get
  rounded.
- Small dots keep their shape, also with a large tolerance.
- Colours, gradients, lines, transparency and the order of shapes stay. Styles
  and text are resolved on the way.

`points_before` and `points_after` in the result show what it did. A drawing
that was made by hand in a design app has few points already and gains little.

Two shapes that touch are redrawn one by one, so a hairline can open between
them. If you see one, lower `tolerance`.

To make a file smaller without touching its outlines, use `vector.svg.optimize`.
