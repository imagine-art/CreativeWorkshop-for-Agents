# Print a 3D model with the fewest supports

`3d.print.orient` finds the best way up for a 3D print, turns the model and seats it on the plate.

```sh
bin/cw run 3d.print.orient figure.stl -o ready/
bin/cw run 3d.print.orient bracket.stl --goal low -o quick/
bin/cw run 3d.print.orient hero.glb --overhang 55 -o ready/
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

- `goal`: what matters most. `supports` (default) needs the least support material. `low` has the fewest layers and prints fastest. `base` has the largest area on the plate, for prints that come loose. The other two decide when several ways are equally good.
- `overhang`: how far a surface may lean out from upright before it needs supports, in degrees. 45 suits most printers.
- `up`: which way is up in your file, for the comparison with before. STL, 3MF and PLY use z, GLB and OBJ use y.
- `format`: `stl` (default), `glb`, `obj` or `ply`.

The folder gets the turned model and a `report` that says what changed: the area that needs supports, the room below it, the height and the area on the plate, each before and after, in the units of the model. A model that already stands well is not turned.

It tries the sides that the model can stand on, up to the 500 largest. Tilted on an edge or a corner, a model can need fewer supports still, but then it hardly touches the plate and comes loose. So a model that is tilted in your file can need more supports after it is laid flat. Resin prints are often tilted on purpose, so this is mostly for filament printers.

The room below the overhangs is measured down to the plate, so supports that end on the model itself need less. It does not look at strength: a print breaks most easily between its layers, so turn a hook or a bracket yourself when it has to carry weight.

If the model has gaps or faces that point the wrong way, run `3d.mesh.repair` first.
