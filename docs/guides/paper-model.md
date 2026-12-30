# Build a 3D model from paper

This unfolds a 3D model into flat pieces with glue tabs and puts them on pages
to print. Cut the pieces out, fold them and glue them together.

```sh
bin/cw run 3d.format.papercraft fox.glb --size 200 -o fox.pdf
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

- Print at 100 % (actual size). The first page has a line to measure, a picture
  of the finished model and the meaning of the lines.
- `size` is the longest side of the finished model in millimetres.
- `detail` is the most triangles to keep. A model with more is simplified first.
  About 100 is a relaxed afternoon, 500 takes patience.
- `tab` is the depth of the glue tabs. Use less for small models. With 0 there
  are none, and you join the edges with tape on the inside.
- `paper` can be `a4`, `a3`, `letter`, `legal` or `tabloid`. Paper of 120 to
  200 g/m2 folds well and holds its shape.

Solid lines are for cutting and dashed lines for folding. Two edges that belong
together have the same number, and each pair has one tab where there is room. An
edge without space for a tab is counted in the result as `edges_without_tab`:
join it with tape.

Colours and textures are printed on the outside. When a model has to be
simplified, each triangle gets the average colour of the part it replaces. To
keep the whole texture, set `detail` to at least the number of triangles, which
`3d.analyze.inspect` shows as `faces`.

Clean, simple shapes work best. Parts that run through each other, such as an
arm pushed into a body, are unfolded one by one and would collide in paper. Join
them first in a 3D program, or with `3d.mesh.boolean` when they are two files.
Very small or thin parts are hard to fold: raise `size` or lower `detail`.
