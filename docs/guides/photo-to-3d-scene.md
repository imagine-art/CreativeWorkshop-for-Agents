# Turn a photo into a 3D scene

First make a depth map, which says how near every spot is. Then give it together
with the photo:

```sh
bin/cw run image.analyze.depth street.jpg -o depth.png
bin/cw run 3d.generate.from-depth depth.png --photo street.jpg -o street.glb
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

Open the `.glb` in Blender, Windows 3D Viewer or a web viewer. The camera that took
the photo is at 0, 0, 0 and looks along -z, with y up. From there the scene looks
like the photo. Move a little to the side and near things shift in front of far ones.

The scene is a surface, not a set of whole objects. It has what the camera saw and
nothing else: behind a person there is a hole in the shape of the person. Small
moves look best. Wires and hairs of one or two points can get lost.

## Distances

An estimated depth map knows what is nearer, but not how far away it is. You say
where the scene begins and ends:

| Setting | Default | What it changes |
| --- | --- | --- |
| `near`, `far` | 1, 4 | Distance of the nearest and the farthest spot in metres. A portrait looks right with 1 and 3, a street with 2 and 40. When things look too deep, bring `far` closer. |
| `view` | 55 | Angle of view along the longer side. About 70 for a phone, 40 for a normal lens, 15 for a long lens. |
| `cut` | 0.06 | A jump in depth larger than this opens the surface. Lower it when things hang together like rubber, raise it when a surface has cracks. 0 never cuts. |
| `detail` | 600 | Points along the longer side. The photo itself keeps its sharpness in a `.glb`. |

## Other depth maps

- **From a 3D program,** where dark is near: `--values dark-is-near`. Give the real
  `near` and `far` of that picture.
- **From a depth camera,** with real distances: `--values millimetres` for a 16-bit PNG,
  `--values metres` for a TIFF with decimals. 0 means unknown and is left out. `near`
  and `far` are then not needed. Add `--limit true` to leave out what is outside them,
  such as a sky stored as a huge distance. A picture with 8 bits cannot hold distances.
- Save a map drawn in rainbow colours in grey first. The colours cannot be turned back.

## Only one person or thing

Remove the background from the photo and give the cutout as `photo`. Transparent
parts are left out:

```sh
bin/cw run image.background.remove person.jpg -o cutout.png
bin/cw run image.analyze.depth person.jpg -o depth.png
bin/cw run 3d.generate.from-depth depth.png --photo cutout.png --far 2 -o person.glb
```

For something to print or carve, use `image.convert.relief` instead. That makes a
closed plate.
