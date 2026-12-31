# Rebuild a 3D model with even faces

Scans, sculpted models and generated models often come as a tangle of long and tiny triangles, with holes and parts that cut through each other. `3d.mesh.remesh` lays a new surface of even, four-sided faces over the shape. This is called retopology. The new model is easier to edit, smooth, bend and paint.

```sh
bin/cw run 3d.mesh.remesh scan.glb --faces 5000 -o rebuilt/
bin/cw run 3d.mesh.remesh parts.stl --layout grid --faces 20000 --format stl -o solid/
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

The folder holds the new model and a report. To see the faces, open the model in a 3D program and turn on its wireframe view.

## What you get

- **One closed surface.** Parts that overlap are joined, and what is hidden inside is left out. Parts that stand apart stay apart. A hollow space inside is filled.
- **The same size and place.** OBJ and GLB have the y axis up, STL and PLY the z axis. If you change between them, the model still stands upright.
- **No colours.** The new surface has new faces, so pictures, colours, bones and movements of the old model do not fit it. Keep the original.

OBJ and PLY keep the four-sided faces. GLB and STL can only hold triangles, so each face becomes two of them there. A 3D program can join them again.

## Faces and layout

`--faces` is the number of four-sided faces, and the result comes close to it. Few faces smooth small details away; more faces keep them.

`--layout flow` lets the faces run along the shape. It suits characters and round things, and takes up to about a minute for 50000 faces. `--layout grid` cuts the shape into a regular grid. It is faster, keeps thin parts and straight walls better, and suits blocks, buildings and models for printing.

The edges of a simple block stay sharp. On more complex shapes, sharp edges and thin corners can be cut off a little. For parts of machines, start with many faces and check the report.

## Check the report

| Name | What it tells |
|---|---|
| `faces`, `corners` | how large the new model is |
| `holes_closed`, `widest_hole` | the holes that got a flat lid, and how wide the widest was |
| `average_side` | the length of a side of a face |
| `average_gap`, `largest_gap` | how far the new surface is from the old one |
| `largest_gap_share` | the largest gap as a share of the longest side of the model |

All lengths are in the units of the model. A large `largest_gap` means that a corner or a thin part got lost. Ask for more faces, or use `--layout grid`.

## Openings

A model needs an inside to become a solid, so holes are closed. A cup or a piece of cloth without any thickness has an opening that should not be closed, and the work stops there instead of filling the cup. Give such a surface a thickness first. If the opening should be closed, as at the cut neck of a scanned head, raise `--hole`, which is a share of the longest side of the model. An opening that another part already shuts does not count.

To only make a model lighter and keep its colours, use `3d.mesh.decimate` instead.
