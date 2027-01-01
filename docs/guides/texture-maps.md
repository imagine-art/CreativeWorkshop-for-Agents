# Give a texture photo depth

A photo of bricks on a 3D wall looks like wallpaper. These maps tell the light
where the surface goes in and out.

```sh
bin/cw run material.texture.make-tileable bricks.jpg -o bricks.png
bin/cw run material.texture.maps bricks.png -o bricks-maps/
bin/cw run material.texture.maps bark.jpg --strength 2 --green down -o bark-maps/
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

| File | Where it goes | Colour space |
| --- | --- | --- |
| `normal.png` | Normal map | Non-colour, linear |
| `height.png` | Displacement or bump | Non-colour, linear |
| `occlusion.png` | Ambient occlusion | Non-colour, linear |

- Does the light come from below, so that bumps look like dents? Set `green` to
  `down`. Unreal Engine and 3ds Max need that; Blender, Unity, Maya and glTF use
  `up`.
- Are the dark stones sunk into light mortar? Use `invert`.
- Too rough? Raise `smooth`, or lower `detail` to keep only the large shapes.
- The edges fit together again if the texture itself is tileable. For a single
  picture, turn `tileable` off.

The relief is a guess: bright parts count as high. That works for bricks, bark,
stone, plaster and cloth in even light. A printed pattern, a stain or a hard
shadow becomes relief too. For a scan of real depth, use a depth map.

## Compress them for a game or website

PNG and JPEG textures unpack to their full size in graphics memory. KTX2 textures stay compressed there:

```sh
bin/cw run material.convert.ktx2 bricks.png -o bricks.ktx2
bin/cw run material.convert.ktx2 bricks-maps/normal.png --kind normal --detailed true -o normal.ktx2
bin/cw run material.convert.ktx2 bricks-maps/occlusion.png --kind data -o occlusion.ktx2
```

Say what the texture holds with `kind`. Data stored as a colour gives wrong lighting. KTX2 files made here hold 8 bits per channel, so a 16-bit map such as `height.png` is refused. If 8 bits are enough, run `image.adjust.levels` on it first, without settings: it saves the map as an 8-bit PNG and loses nothing else. Each side is rounded to a multiple of four pixels, and `max_size` is never passed. The file includes smaller copies (mipmaps) for viewing from a distance. The engine or viewer must support KTX2 with Basis Universal.

No photo at hand? [Draw a texture](make-a-texture.md) from a few colours.
