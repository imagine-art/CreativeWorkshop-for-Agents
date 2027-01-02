# Make a 3D model from photos

Walk around a thing with your phone, take 20 to 40 photos, and `3d.generate.from-photos` turns them into a 3D model with its real colours. This is called photogrammetry, or a 3D scan. It needs no special camera and no graphics card, and the photos never leave your computer.

![Photos of an apple, the model made from them, and its plain shape](make-a-3d-model-from-photos/apple.jpg)

Top: 4 of the 41 phone photos (from [825F-photogrammetry](https://huggingface.co/datasets/8-2-5/825F-photogrammetry), WTFPL). Bottom: the model, and its shape without colours.

Put the photos into one ZIP file, then:

```sh
bin/cw run 3d.generate.from-photos photos.zip -o scan/
bin/cw run 3d.generate.from-photos photos.zip --detail high --height 0.08 -o scan/
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

The folder holds `photos.mesh.glb`, which opens in 3D programs, game engines and web pages, and the report `photos.report.json`.

## How to take the photos

- **Go all the way around**, in small steps. Each photo should show at least two thirds of what the one before shows. A second circle from higher up adds the top.
- **Do not move the thing**, and do not turn it on the table. Move yourself.
- **Put something with a pattern under it**, such as a printed cloth, a newspaper or a wooden floor. The pattern tells where each photo was taken.
- **Fill most of the photo** with the thing, but keep some of what is around it in view. Do not zoom in between.
- **Use soft, even light.** A cloudy day or a bright room is best. Flash and hard shadows move with you or hide parts.
- **Keep the photos sharp.** Blurred ones often cannot be fitted in.

Plain, shiny, see-through and very thin things are hard, because one spot of them looks like the next, or different from every side. Where nothing can be measured, the outline of the thing in the photos gives the shape, and this works best if its colours differ from what is around it. Hair, leaves that move in the wind, glass and mirrors do not work.

A thin, flat part that lies on the table, such as the foot plate of a lamp, is taken for a part of the table and cut away with it. Put the thing on a small box if that part matters.

JPEG, PNG, WebP and TIFF photos can be read. An iPhone may save HEIC files, which cannot: choose Settings, Camera, Formats, Most Compatible before taking the photos, or export them as JPEG.

## Settings

| Setting | What it does |
|---|---|
| `--keep object` | cuts out the thing that all photos look at, without the table or floor it stands on, and closes its underside |
| `--keep everything` | keeps what is around it as well, such as a piece of a street or a wall |
| `--detail low` | up to 30,000 triangles, for a quick look |
| `--detail normal` | up to 100,000 triangles and a picture of up to 4096 pixels |
| `--detail high` | up to 300,000 triangles and a picture of up to 8192 pixels; takes several times as long |
| `--height 0.08` | how tall the model should be, in metres; photos cannot tell if an apple or a house was in front of the camera |

The model stands upright in the middle, and its front is what the first photo shows. If up is not up, hold the camera level when taking the photos.

## How long it takes

On an ordinary computer with four cores, 40 photos take about six minutes with normal detail and 15 to 20 minutes with high detail, which also needs about 6 GB of free memory. More photos take longer. Of more than 100 photos, 100 are picked evenly.

## Check the report

| Name | What it tells |
|---|---|
| `photos`, `photos_used` | how many photos were read, and how many could be fitted together |
| `not_used` | the names of the photos that did not fit |
| `measured` | the part of the surface that was measured, from 0 to 1; the rest is guessed from the outline in the photos |
| `size_m` | width, height and depth of the model in metres |
| `warnings` | what to doubt, in plain words |

If many photos were not used, the steps between them were too large or the thing had too little pattern. If the photos show the thing from one side only, the model is open at the back instead of inventing one.

How exact it is depends on the photos. These tests used 36 made-up photos each of models whose true shape is known. The numbers are the distance from the true surface, as a part of the longest side:

| Thing | Half of the surface is off by less than | Nine tenths by less than | `measured` |
|---|---|---|---|
| wooden lantern post | 0.13 % | 0.25 % | 1.0 |
| dressmaker's dummy | 0.20 % | 0.35 % | 0.99 |
| old camera on a tripod | 0.23 % | 0.65 % | 0.96 |
| shiny radio | 0.49 % | 1.7 % | 0.53 |
| plain, glossy bottle | 0.57 % | 1.2 % | 0.59 |

## What to do next

Make it lighter for a web page with `3d.mesh.decimate`, prepare it for a 3D printer with `3d.print.ready-mesh`, or film it with `3d.render.turntable`.
