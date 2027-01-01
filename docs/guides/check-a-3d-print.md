# Check a model before you print it

```sh
bin/cw run 3d.analyze.printability vase.stl -o check.json
bin/cw run 3d.analyze.printability hero.glb --height 120 --bed 256x256x256 -o check.json
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

`ready` is false when something stops the print. `problems` says in plain words
what is wrong and what to do about it:

| Problem | What it means | What helps |
| --- | --- | --- |
| `gaps`, `inside-out` | The printer cannot tell inside from outside | `3d.mesh.repair` |
| `part-inside-out` | One of several parts faces the wrong way and may be missing in the print. Hollow spaces are not meant | `3d.mesh.repair` |
| `buried-part` | A closed surface lies inside solid material | Turn it around if it should be hollow, or remove it |
| `too-large` | It does not fit the bed, also not when turned by 90 degrees | Print it smaller. The report says at how many percent it fits. |
| `overhang` | Parts lean out so far that they need supports | Turn the model, or switch supports on |
| `thin-walls` | Walls thinner than the printer can make | Print it larger, or thicken the walls |
| `small-base` | Little of it touches the plate, so it can come loose | Use a brim, or cut the underside flat |
| `tiny` | The file is probably in metres or inches | Set `height` |

Everything else is in the report too: the size, the volume, the weight if it is
printed solid, the area that hangs over and the thickness of the walls. A print
with 15% infill weighs far less than the solid weight.

Set `thinnest_wall` to what your printer can do: about twice the width of the
nozzle, or 0.5 for resin. Walls are measured at 3000 places, spread evenly over
the surface, so a single thin hair can be missed.

The model is checked as it stands in the file. When it lies on its side, set
`up`, or turn it with `3d.mesh.transform`.
