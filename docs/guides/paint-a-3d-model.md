# Paint a 3D model

`3d.uv.unwrap` cuts the surface of a model into pieces and lays them flat on one square picture, like the pieces of a sewing pattern. You can paint on that picture in any drawing program and put it back on the model.

```sh
bin/cw run 3d.uv.unwrap robot.glb --size 2048 -o unwrapped/
bin/cw run 3d.uv.unwrap robot.glb --size 2048 --painting painted.png -o painted/
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

1. The first command makes three files: `robot.mesh.glb`, `robot.picture.png` with its colours laid out flat, and `robot.layout.png` with only the outlines of the pieces.
2. Open the picture in a drawing program. Put the layout on a layer above it, paint below, and hide the layout before you save. Keep the picture square.
3. The second command puts your picture on the model. Use the original model again, with the same `--pieces`, `--size` and `--gap`, because these decide where each piece lies.

You can also paint on an empty, see-through picture. Where you paint nothing, the old colours show. For a model with see-through parts this is different: there, the see-through parts of your painting become see-through on the model.

## What stays the same

- The model looks as it did before. Its colours, from pictures, plain materials or painted corners, are drawn into the one new picture. A large old picture can lose fine detail; choose a larger `--size` then.
- Everything else in a GLB or glTF stays as it is: parts, bones, movements, cameras, lights and notes.
- Bumps, shine and glow keep their own pictures. These use the old layout, which is kept in the file as a second one, so do not paint them on the new layout.
- Each face of a mesh has its own place in the picture. If several objects share the same mesh, painting one still changes all its copies.
- If a file holds several looks to choose from, the new picture belongs to the one that it opens with. The others keep their own pictures, but not colours painted on corners.

The result is always a GLB. OBJ, STL and PLY models work too. One without colours becomes light grey or white, which is a good start for painting. A glTF that needs other files next to it, or that is packed with Draco or meshopt compression, has to be exported again as an ordinary GLB first.

## Pieces

The more a surface bends, the more it has to be stretched or cut to lie flat. `--pieces few` makes fewer seams to paint across. `--pieces many` stretches the surface less. To see the difference, put numbered squares on the model and look at it:

```sh
bin/cw run 3d.uv.unwrap robot.glb --look checker -o test/
bin/cw run 3d.render.still test/robot.mesh.glb -o checker.png
```

Scanned models with a very rough surface fall into thousands of tiny pieces. Make them lighter with `3d.mesh.decimate` first.
