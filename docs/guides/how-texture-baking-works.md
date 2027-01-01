# How texture baking works

[Bake a 3D model into texture maps](bake-a-3d-model.md) tells how to use `3d.texture.bake`. This page tells what
happens inside, so that you can choose its settings and judge the result.

## A map and a layout

To put a picture on a 3D model, its surface is cut into pieces and laid flat, like a sewing pattern. That is the
**layout**: it gives each point of the surface a place on a square picture. A **map** is such a picture. Each pixel
says what the surface is like at its place.

If a table top 1 m wide fills a map of 2048 pixels, a pixel is half a millimetre wide. At 1024 it is one millimetre,
and finer lines are lost.

## Why bake

Many models bring a set of pictures for each material. Baking draws them all onto one layout. Four materials with four
pictures each take about 358 MB of graphics memory at 2048 pixels, one baked set of four takes 89 MB.

Baking also works out where the model shades itself, once and not again for each frame. The price: the result is fixed,
and a new layout can leave a part fewer pixels than its old picture had.

```text
robot.glb
  -> read the parts, materials and pictures
  -> does the model's own layout serve?   yes: keep it   no: cut, lay flat and pack the pieces
  -> draw each map in several passes, and shoot rays for the shade
  -> average the passes, draw the margins, fill the empty area
  -> robot.maps.zip   six pictures
  -> robot.mesh.glb   the model with the maps; parts that became alike share a material
```

## The six maps

| Map | What a pixel holds | A sign that it is wrong |
| --- | --- | --- |
| `base_color.png` | The colour without any light | Shadows in it: the old picture had them already |
| `occlusion.png` | White is open, black is closed in | Spots like sand, or black under a sticker |
| `roughness.png` | Black is shiny, white is dull | Shine on dull places: it is read as a colour |
| `metallic.png` | White is metal, black is not | White on wood: the part has no material |
| `normal.png` | Which way the surface leans | Bumps look like dents: green is read upside down |
| `emissive.png` | The colour that glows, not its strength | A lamp is black |

Colour and glow are stored as sRGB, the others as plain numbers. A program that reads roughness as a colour takes the
middle value 0.5 for 0.21, which is too shiny. In the normal map (128, 128, 255) is flat. A part without a material
counts as metal in glTF.

Compare the model before and after, from near. `3d.render.still` does not draw the occlusion: look at the map itself.

## How the shade is made

Imagine standing on one pixel under an even, grey sky. Where a wall or a roof hides part of the sky, less light
arrives. The bake finds out by shooting rays in many directions. The nearest surface on a ray counts: fully if it is
very close, half at half the reach, not at all from the reach on. `--reach` sets that distance.

Under a wide ceiling at half the reach, 75% of the light is left, and not 50%. Only the ray straight up meets it that
soon. Slanted rays travel further, and many pass the reach first.

Each pixel tries directions of its own, so neighbours get slightly different answers. That is **grain**. More rays make
the answers agree, but each ray costs time. Measured on one open scene at 2048 pixels:

| `--quality` | Rays for a pixel | Grain, in steps of 255 | Seconds for the whole run |
| --- | --- | --- | --- |
| `draft` | 8 | 10 | 8 |
| `fast` | 32 | 3 | 26 |
| `clean` | 64 | 2 | 38 |
| `finest` | 256 | 0.7 | 95 |

With `clean` the shade is more than half of the work. If nothing shades the model, as with a cube, all levels but
`draft` stop after a quarter of the rays. Grain is not smoothed away, since that would blur thin creases too.

## Borders: passes, margins, filling

**Passes.** Where red meets blue inside one pixel, a single look finds one of them, and the border becomes a staircase.
So on a new layout the bake looks 16 times (4 with `draft`), each time a part of a pixel further on, and takes the
average. If 11 of 16 looks find red, the pixel is 69% red. Colours are averaged as light: half red and half blue gives
(188, 0, 188), not (128, 0, 128).

**Margins.** A viewer mixes each pixel with its neighbours, at the rim of a piece also with those outside it. So each
piece gets a margin in its own colours, half as wide as `--gap`.

**Filling.** From far away a viewer reads small copies of the map. At 1/16 of the size, one pixel stands for 16 by 16
pixels, and a margin of 8 is used up. So the whole empty area is filled from the pieces around it. In a test the seams
at that size were then 3.5 of 255 steps off, and 14 with one average colour in the empty area.

## Bumps belong to their tangents

A pixel of a normal map says something like "lean 10 degrees to the right". Right is a direction on the picture. The
**tangent**, stored at each corner of the model, tells where it points on the surface.

On a new layout the pieces lie turned, so right points elsewhere. With the old pixels and new tangents, the bumps of a
test ball were 19 degrees off on average. With no bumps at all it was 15. So the bake turns each direction into the
new layout and writes fresh tangents, by the MikkTSpace standard.

Mirrored parts need care:

- **Mirrored halves on one place.** The fourth number of a tangent, 1 or -1, marks the mirrored side. If another
  program drops it, one half is lit from the wrong side.
- **A whole mesh shown mirrored.** three.js reads fresh tangents wrongly there: 19 degrees off, and 1.7 without them.
  So the bake leaves them out and says so.

## When the model keeps its own layout

Pictures that lie on a kept layout as they are, in the size of the maps, come back as they were, but for a step of 1 in
255 here and there. On a new layout they are drawn anew, and the pieces never fill the square: in one sample model they
filled 53% of it. `finest` also tries to pack them by their outlines and not by their boxes, which can fill more.

`--layout auto` keeps the layout if all of it lies inside the picture, every surface has room, and surfaces that share
a pixel look the same. Otherwise it makes a new one and tells why.

## Stacked surfaces

Artists lay equal parts on one place, such as 16 bolts, so that each gets more pixels. The colours fit all of them,
the shade may not. If a floor below a roof gets 18% of the light and an open floor 100%, on one place both show 59%.

`auto` tries this on a small map. If more than 2% of the surface would be off by more than 25 of 255, it makes a new
layout. Otherwise the parts go on sharing one shade.

## Merging materials

After a bake the differences are in the maps, so materials that say the same become one. Neighbouring parts of a mesh
with one solid material are then joined too. A program draws a part in one step, so fewer parts are faster.

Parts must not share where a material still says something of its own: see-through, glass, cut-out, seen from both
sides, a clear coat, the strength of a lamp. A lamp of strength 5 cannot share with one of strength 1. A material that a
movement or a click changes stays alone too, or the change would hit all parts.

## How this is tested

A test that repeats the formula of the code repeats its mistakes. So each result is checked in a second way:

- **Shade:** the exact formula for a floor beside a wall and for two parallel sheets.
- **Borders and filling:** the true share of each colour, and the map shrunk to 1/16.
- **Bumps:** tangents from a second calculation and from Blender, and the map read as a viewer reads it.
- **Layouts and merging:** a small model for each reason to keep, replace, merge or leave apart.

Then the code is **broken on purpose**, one rule at a time: no margin, too few rays, green turned round. Each time a
test has to fail. If none does, a test is missing. Do the same when you change a rule:

```sh
.cw/envs/blender/bin/python -I providers/blender/tests/test_adapter.py
```

Averages hide thin faults. Without margins, the average difference between two views rose only from 0.6 to 1.1 steps,
but the black lines were plain to see. Look at the worst place, not at the average.

## What you see, why, and what to do

| What you see | Why | What to do |
| --- | --- | --- |
| Grain in dark places | Few rays | `--quality clean` or `finest` |
| Stairs where two colours meet | `draft` looks only 4 times | `--quality fast` or above |
| Blurred writing, leather or cloth | Fewer pixels than in the old pictures | The `--size` that the warning names |
| Lines at seams, only from far away | The pieces lie too close together | `--layout new`, or a larger `--gap` |
| Bumps look like dents | The program expects green down | Invert the green channel |
| Creases much too dark | The program adds a shade of its own | `--occlusion none` |
| Black under a sticker | It floats higher than `--near` | Raise `--near` |
| A dark patch under nothing | A stray surface floats there, seen from its back | Delete it, or raise `--near` |
| A wrong shade in two places | They share a place in the layout | `--layout new` |
| A program misses its materials | They were merged | `--materials keep` |
