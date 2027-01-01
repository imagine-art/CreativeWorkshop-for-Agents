# Bake a 3D model into texture maps

`3d.texture.bake` draws the colour, the soft shade (ambient occlusion), the roughness, the metallic values, the bumps
and the glow of a model into pictures that all share one layout. You get the pictures, and the model with these pictures
on it, for a game engine, the web or AR. What happens inside is told in
[How texture baking works](how-texture-baking-works.md).

```sh
bin/cw run 3d.texture.bake robot.glb -o baked/
bin/cw run 3d.texture.bake robot.glb --size 1024 --quality fast -o baked-web/
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

Each command makes two files: `robot.mesh.glb`, the model, and `robot.maps.zip` with six pictures:

| File | What it shows | Place in a glTF material | Colour space |
| --- | --- | --- | --- |
| `base_color.png` | The colour, and the opacity if the model has see-through parts | Base colour | sRGB |
| `occlusion.png` | Where the model shades itself: white is open, black is closed in | Occlusion, red channel | Linear |
| `roughness.png` | Shiny is black, dull is white | Metallic-roughness, green channel | Linear |
| `metallic.png` | Metal is white | Metallic-roughness, blue channel | Linear |
| `normal.png` | Which way the bumps lean: green is up (+Y), and light blue is flat | Normal | Linear |
| `emissive.png` | What glows, and in which colour; all else is black | Emissive | sRGB |

The model itself holds the colour, and one picture with the occlusion, roughness and metallic in its red, green and blue
channels. If it has bumps or a glow, it also gets a picture for each. That of the glow can be black, where materials are
merged and one names a glow that gives no light. The ZIP has all six in any case.

`normal.png` holds the bumps with their strength, turned to the shared layout. Where the bumps had another layout, the
model also gets fresh tangents, the directions that the picture is read by. They follow MikkTSpace, the standard of game
engines.

`emissive.png` holds the picture of the glow times its colour. How strong a lamp is stays in the material. A weak colour
with a great strength is drawn as bright as it can be, and the strength is lowered to match. So if you use the ZIP
without the model, take the strength from the material in the new GLB (`emissiveStrength`, or 1 if it names none), not
from the old one.

The input can be GLB, STL or PLY, an OBJ that names no colour file (`.mtl`), or a glTF that holds everything inside. An
OBJ that names one, or a glTF that needs other files next to it, has to be exported as GLB first. The result is always
a GLB.

## All settings

Nothing has to be set. These eight are there if you want something else:

| Setting | Values | Default | What it does |
| --- | --- | --- | --- |
| `--size` | 128 to 8192 | 2048 | Width and height of each map in pixels: more detail, more time |
| `--quality` | `draft`, `fast`, `clean`, `finest` | `clean` | How free of grain the soft shade is |
| `--occlusion` | `bake`, `keep`, `none` | `bake` | Makes a fresh shade, keeps the model's own, or none |
| `--reach` | 0.01 to 1 | 0.1 | How far away things still shade each other, as a share of the longest side |
| `--near` | 0 to 0.01 | 0.0001 | Things closer than this share do not shade each other, such as stickers |
| `--layout` | `auto`, `keep`, `new` | `auto` | Keeps the model's own layout where it works, or makes a new one |
| `--gap` | 1 to 64 | 16 | Pixels between two pieces of a new layout |
| `--materials` | `merge`, `keep` | `merge` | Joins materials that are the same after the bake, or keeps each one |

![What quality, size, occlusion, reach and near change](bake-a-3d-model/settings-look.webp)

![What layout, materials and gap change](bake-a-3d-model/settings-files.webp)

## What stays the same

- Meshes, bones, movements, cameras and notes stay, and so do extensions that the bake does not know. "Limits" and
  "Rare cases" name the few movements that do not, and "Materials" says which parts of a mesh become one.
- Some bumps and glows cannot go into the maps. They keep their old picture and layout in the model, and the map is flat
  or black there. Bumps stay on brushed metal, where a clear coat or another look of the part has bumps of its own, and
  where a movement or a click changes them. A glow stays where a movement or a click shifts its picture. Both stay where
  their picture cannot be read.
- Colours painted on corners go into the picture, but only the first set of them. If the file has more sets, they stay,
  and the first one becomes plain white.
- If a file holds several looks to choose from, the maps belong to the one that it opens with. The others keep
  their own pictures, but not colours painted on corners.

## Which settings for which job

The size saves the most time, so choose it first:

- `--size 1024` is enough for the web, a phone or a small object on a page. Each map has a quarter of the pixels of the
  default, and the scene below took 15 seconds, not 38.
- `--size 2048`, the default, is for a finished model that is seen on a monitor.
- `--size 4096` is for a model that is seen from very near. It needs about 2 GB of memory for a small model. Many
  triangles take more: a chess set with 574,000 needed 3.9 GB, and 3.6 GB at 2048.
- `--size 8192` is for a large model that is seen from very near on a strong computer. It needs 2.5 to 4 GB of memory,
  and the finished model about 1.4 GB of graphics memory, more with old pictures that stay. Phones and many browsers may
  not have that.

Twice the size takes two to three times as long, and from 2048 on about four times. At 8192 the scene below takes
about ten minutes with `clean`.

**Bake a large scene, such as a street, in a few parts.** A new layout gives every surface the same pixels for each
metre, so far houses take the room of what stands in front. Divide the scene by how near the viewer comes to things, and
bake each part by itself. On a street corner in one set of 8192 pixels, the menu in front of the restaurant could not be
read any more. In three parts it could: the corner itself, the houses beside it and the far square. Parts do not shade
each other, so a table leaves no soft shade on a ground that is another part: keep together what stands together. And
set `--reach`: it is a share of the longest side of each part, and the default of a tenth is 5 metres on a street of 50.
For a shade that reaches 1.5 metres, take 0.03 there, and 0.015 for a part of 100 metres.

| `--quality` | For | What you see | Seconds at 1024 | At 2048 | At 4096 |
| --- | --- | --- | --- | --- | --- |
| `draft` | A look while you work | Clear grain, and borders a little rough | 3 | 8 | 35 |
| `fast` | The web or AR, seen on a phone | On a monitor a trace of grain in dark places | 10 | 26 | 113 |
| `clean` (default) | A finished model on a monitor, also close up | No grain at normal size | 15 | 38 | 161 |
| `finest` | Dark, tight models, or maps to work on | No grain for a keen eye either | 47 | 95 | 440 |

The seconds are rough, for an open scene of 5,500 triangles on four threads of a laptop with an M4 Pro. A model that
nothing shades, such as a plain cube, is done sooner: it took 4 seconds with the defaults.

For each pixel of the occlusion `draft` shoots 8 rays, `fast` 32, `clean` 64 and `finest` 256. Smaller maps get more,
since their pixels are seen larger: twice as many up to 1448 pixels, and four times as many up to 724.

- On that scene and on a dark one, `clean` differed from `finest` by 0.3 and 1.2 of 255 on average at 1024 pixels, and
  by 52 at most in a single pixel.
- The model brings a good shade of its own: `--occlusion keep` takes less than half the time.
- If the model keeps its layout, a size above that of its own pictures adds no detail to them, only to the shade.
- Only `finest` also tries to pack the pieces of a new layout by their outlines, which can leave more pixels for each.
  That takes a few seconds for ordinary models, but can take more than a minute for a few very jagged pieces.

## Layout

- `--layout auto` keeps the model's own layout if every surface has room on it and none shares a pixel with one that
  looks different. Mirrored halves on one place look the same, so they stay, and a picture that is turned, repeats or
  uses another layout is no reason for a new one. An overlap narrower than about one and a half pixels can go unseen,
  also with `keep`. If all pictures for a map lie on the kept layout as they are and have the size of the maps, they
  come back as they were, but for a step of 1 in 255 here and there. A factor, a strength or a bump whose direction is
  not one long goes into the map.
  `auto` makes a new layout if a part has none, if a corner lies outside the picture, if a surface has no area in it, if
  the layout is smaller than a pixel, if surfaces that look different share pixels, or if the surfaces of the layout add
  up to more than 16 times the picture.
- Surfaces that share a place on a kept layout, such as mirrored halves or equal bolts, show one shade. If at least 2%
  of the surface shares its place, the bake first tries on a small map how each is shaded. If all on a place are shaded
  alike, which is usual, one of them gives the shade and the bake takes hardly longer. If one is not, or if the small
  map cannot tell, as with more than 32 on one place, it draws the shade of each for itself, and the map holds the
  average. That takes two to four times as long. Of more than 32 on one place, 32 from all over the file stand for the
  rest. If less than 2% of the surface shares its place, the surface drawn last gives the shade.
- If that average would be off by more than 25 of 255 on more than 2% of the surface, as with a wall picture that is
  used in bright and in dark places, `auto` makes a new layout. The detail of the old one may be lost then:
  `--layout keep` or `--occlusion keep` keeps it. With `--occlusion keep` or `none` nothing is tried, since no shade is
  baked. Strips narrower than a pixel of the small map, about 8 pixels at 2048, show the average without a warning and
  without a new layout.
- `--layout keep` uses the layout even if surfaces that look different share a place in it. The one drawn last then
  gives the colour and the other values, and all of them show it. It is refused if a part has no layout, if a corner
  lies outside the picture, or if the surfaces of the layout add up to more than 16 times the picture.
- `--layout new` always makes a new one.
- In a new layout, long bent pieces such as window frames, rims and cornices are cut into straighter parts, since each
  would keep a large square of the map empty. That is done only if every surface then gets at least a tenth more pixels
  in each direction.
- `--gap` is the room between two pieces of a new layout, 16 pixels if nothing is said. It gets smaller where it would
  take too much room from the pieces, as with very many pieces or small maps. The margin drawn around each piece is half
  of it, at least one pixel, with a kept layout as well.

## Materials

After a bake the colours are in the pictures, so most parts no longer need a material of their own. They share one, and
a program can draw them faster. Materials that become one get the name `baked`. Parts of one mesh that follow each other
and share a solid material can also become one part, which a program draws in one step.

Solid, cut-out, see-through and glass parts never share one. Nor do parts that differ in something that is not in the
maps, such as how strong they glow or whether they are seen from both sides. A material that a movement or a click
changes stays alone.

`--materials keep` leaves every material under its name, and every part on its own. Choose it in three cases:

- A program finds the materials by their names, or the parts of a mesh by their place in it.
- The file uses an extension of its own that names a material by a bare number. Merging cannot see such a number, and
  the parts may have moved to another material.
- A room and the things in it are one mesh, and you draw the model with `3d.render.still` or `3d.render.frames`. If
  they share one material, the things can lose their shadows there.

## Warnings

`bin/cw run` prints a warning in these cases. The files are made all the same.

- **The model's own layout was replaced**, and why. The maps fit the new layout, so there is nothing to do, unless you
  have pictures outside the file that were made for the old one.
- **Pixels of the new layout are used by surfaces that lie on each other**, with their number. One of them can show the
  look of the other there. This is rare: the bake cuts such places apart. But it compares no more than about 30 million
  pairs of triangles that are close to each other, and cuts no more than a million that lie on each other. Where
  thousands of long thin triangles meet in a point, or thousands lie on one spot, it can be more. Lay the model out in a
  3D program and choose `keep`.
- **A part gets more than 2 times fewer pixels than its own pictures have for it.** A large old picture, or one that
  repeats, loses its fine detail in the maps. All pictures that go into the maps count, the bumps too, and the one that
  loses most is told. Choose the size that the warning names, if it names one. It is an estimate: a wide `--gap` leaves
  less room for the pieces, and a larger size may be needed. Where a small picture repeats many times, as on paving, the
  number can be more than 1000 and still nothing is missed from where you look: compare the two models there.
- **Pieces are too small for a pixel**, with their share of the surface. They may show the colour around them. Choose a
  larger `--size`, up to 8192.
- **The pictures of this model take much graphics memory**, with the amount. This comes only above 4096. Old pictures
  that stay in the model count too. It says "at least" when one of them is too large or of a kind that is not opened
  here.
- **Pixels are used by surfaces that look different there**, in their materials, in the colours of their corners or in
  the places of their pictures. This comes only with `keep`. Where such surfaces share a place, all show the look of one
  of them. Choose `auto` or `new`.
- **Surfaces share their place with others that are shaded otherwise**, with their share of the surface. They show an
  average. With `keep`, choose `auto` or `new`. With `auto` it comes only if no new layout could be made: the model
  falls into too many pieces for this size, or a picture that stays in the file names its layout by a broken number. The
  warning says which, and what to do.
- **Bumps or a glow stay on their old layout**, with the material and the reason. They look as before. With a kept
  layout the warning says that they are not in `normal.png` or `emissive.png`: the model still shows them, the ZIP does
  not.
- **Materials are left**, and in what they differ. Make that the same in a 3D program if you want fewer.
- **Parts move apart**, or a mesh stands in several of them. See "Occlusion".
- **A mesh is shown mirrored**, and its bumps had another layout. It gets no tangents, since three.js reads them wrongly
  on a mirrored copy. Viewers then make their own.
- **A mesh is shown stretched in more than one way.** Its bumps fit the first copy, and are less exact on the others.
- **A mesh has shape keys.** The maps show the shape without them, also where the file sets one.

## Occlusion

`--occlusion` says where the shade comes from:

| `--occlusion` | What the map holds | If the model has an occlusion picture already |
| --- | --- | --- |
| `bake` (default) | A fresh shade | The darker of the two counts at each pixel, so nothing is shaded twice |
| `keep` | Only what the model brings, white where it brings nothing | It stays as it was made, with its strength |
| `none` | White, and the materials name no occlusion | It is left out, and the run says so |

- The artist's shade is good: `--occlusion keep`. The engine makes its own: `--occlusion none`. The shade takes most of
  the time of a run, so both are more than twice as fast. `--reach` and `--near` then do nothing.
- With `keep` the run says so if no part has an occlusion picture that it can read. With `none`, another look that the
  file holds keeps its own picture.
- `--quality` says how many rays look for nearby surfaces, and so how clean the shade is. "Which settings for which
  job" tells the levels apart. Nothing is smoothed afterwards, so that a thin crease stays thin.
- `--reach` says how far a surface looks for others that shade it, as a share of the model's longest side. The shade
  fades out over this distance: a wide roof leaves 19% of the light at a tenth of the reach, 44% at a quarter, 75% at
  half, and all of it from the reach on. The default, 0.1, gives broad, soft shade. A smaller one keeps it closer to the
  creases.
- With many small things in one scene, the longest side is that of the whole scene. On a table of 4 m, even the smallest
  `--reach`, 0.01, is 4 cm. If that is too far for the things on it, bake each in a file of its own.
- Parts that move apart do not shade each other, so a door that opens leaves no shade behind. Parts that stand still, or
  that hang below the same node that moves, shade each other. Parts that move alike, each by a node of its own, count as
  apart.
- A mesh on bones is baked alone, in its stored pose. Other parts do not shade it, it shades no other part, and
  `--reach` and `--near` are shares of its own longest side.
- Hard and smooth edges follow the file. A sheet that is seen from both sides gets the shade of its front.
- See-through parts let light through, and so does glass (a material with transmission), also when it is coloured or
  thick. Only the share of the material that is not metal counts as glass. With `--occlusion keep` or `none` glass
  changes nothing in the maps.

Parts closer together than `--near` do not shade each other. So a decal, or a painted line on its own strip, leaves no
black under it. The default is a ten-thousandth of the longest side: 0.4 mm on a table of 4 m. Raise it for decals that
float higher. The price is the shade that close to every crease: at 256 pixels, 0.01 turned the first row of
pixels at the foot of a wall white and made the second much lighter. Even with 0, surfaces closer than a
hundred-thousandth of the longest side do not shade each other.

A dark patch with nothing above it can come from a stray surface that floats there with its back to you. A viewer leaves
it out if its material is one-sided, but it shades what is under it like any other. Delete it in a 3D program, or raise
`--near` above its distance.

Where one part stands exactly on another, the top and the sides of that part shade the surface hidden under it. Under a
plate half as thick as the reach 75% of the light is left, under a thinner one or a table leg less.

## When you use the result

- Bake before you compress a model. One with mesh compression is refused, and so is one in which a picture that
  goes into the maps is packed only for graphics cards.
- The factors of colour, roughness and metallic are 1 afterwards. So are the factor of the glow and the scale of the
  bumps, if the model has any. Code that sets them now multiplies the maps. Only where a movement or a click changes the
  colour or the strength of a glow, these stay in the material, and the map holds the picture alone, or white if there
  is none.
- The normal map is `+Y`, as glTF has it. For a program that expects `-Y`, invert its green channel.
- A light map on top that holds the same soft shade darkens the model twice.
- Other layouts keep their numbers. With a new layout, the old first one moves to the first free number if a picture
  still uses it. If none does, it is left out.
- The pictures in the ZIP count from the top left, as the layout in the GLB does.
- Uncompressed and with its smaller copies, each picture in the model takes about 22 MB of graphics memory at 2048
  pixels, so 89 MB for all four. At 1024 it is a quarter of that, at 4096 four times as much, and at 8192 sixteen times.
- The same model and settings give the same bytes on the same machine and Blender. On another system the pieces of a new
  layout may lie elsewhere.

## Limits

- The bake reads only what the file holds. Turn patterns that a 3D program computes into pictures before you export.
- Save the pictures of the model as PNG, JPEG or WebP. BMP, PSD, SGI, TGA and TIFF work too. A picture whose true size
  cannot be told before it is opened is refused (`picture.unreadable`): AVIF, HEIC, DDS, JPEG 2000, HDR or EXR. An AVIF
  is refused also when the file names a plain PNG as its fallback.
- A picture with more pixels than 8192 by 8192 is refused as well. If only bumps or a glow use a picture that breaks one
  of these two rules, the model is baked and they stay as they are. A picture that the maps do not need refuses nothing:
  that of the occlusion with `--occlusion none`, and that of glass with `--occlusion keep` or `none`.
- A model with more than a million triangles is refused. Make it lighter in a 3D program first. For a model without
  pictures, bones and movements, `3d.mesh.decimate` does it too.
- A scan that falls into too many pieces for the maps is refused. Choose a larger `--size`, or make it lighter.
- In a GLB or glTF, a part without a material is baked as metal, since the format says so. After `3d.uv.unwrap` the same
  part is no metal. If the part is not metal, give it a material that says so.
- A movement that changes a baked value of a material that the parts show, such as its colour, is refused
  (`model.animated-material`). Bake the model without that movement. A click that changes one is not refused, and then
  works on top of the maps: a part that it turns red shows its baked colour times red.

## Rare cases

- If a mesh is used several times, the first copy decides the shade for all. The others shade it, but copies made by the
  instancing extension do not. Neither do parts that only another scene of the file shows.
- A part that the file hides (`KHR_node_visibility`) still shades the others. Take it out before the bake.
- A copy that is pressed flat or to a point (a scale of 0) casts no shade on other parts. A part whose only copy is
  pressed flat gets no shade from other parts either.
- The bake looks through up to 64 clear layers. What lies behind more of them casts no shade.
- Lines, or another look of a part, can share a material with a part that is baked. They get a copy of it with the old
  look. A movement of the material moves the copy too, but a click changes only the baked part.
- Movements of the first set of corner colours are left out. With a new layout, a movement of the old first layout
  stays only if a picture still uses that layout.
- With the old specular-glossiness extension, a viewer that reads it keeps the shine from there and gets the baked
  colour and occlusion. Any other viewer gets one minus the glossiness as roughness, and metallic 0.
