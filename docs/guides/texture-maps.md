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

No photo at hand? [Draw a texture](make-a-texture.md) from a few colours.
