# Make a brick, wood or stone texture

Bricks, tiles, wooden floors, flagstones, terrazzo, marble, plaster and fabric in
your own colours. They repeat without a seam, and you need no photo.

![The eight styles](make-a-texture/styles.jpg)

Put the colours in a file, such as [wall.palette](make-a-texture/wall.palette).
The last one goes into the joints:

```json
{"colors": ["#a6492f", "#8f3d2a", "#b8623f", "#c9bfae"]}
```

```sh
bin/cw run material.generate.procedural wall.palette -o wall/
bin/cw run material.generate.procedural wall.palette --style planks --count 6 --wear 0.8 -o floor/
```

Or take the colours from a photo of a real wall:

```sh
bin/cw run image.analyze.palette house.jpg --colors 4 -o house.palette
bin/cw run material.generate.procedural house.palette --joint_color lightest -o wall/
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

| File | Where it goes | Colour space |
| --- | --- | --- |
| `color.png` | Base colour | sRGB |
| `normal.png` | Normal map | Non-colour, linear |
| `height.png` | Displacement or bump | Non-colour, linear |
| `roughness.png` | Roughness | Non-colour, linear |
| `occlusion.png` | Ambient occlusion | Non-colour, linear |

- Want another wall of the same kind? Change `seed`.
- Does the pattern catch the eye when it repeats? Raise `count` and make the
  texture cover more of the wall.
- For a polished floor, set `polish` to 0.8. For new work with straight edges,
  set `wear` to 0.
- Do bumps look like dents? Set `green` to `down`. Unreal Engine and 3ds Max need
  that; Blender, Unity, Maya and glTF use `up`.

The surfaces are drawn, not photographed: good for games, plans and backgrounds,
but a close-up of a real material needs a scan. The largest size, 4096, takes
a minute or two and about 3 GB of memory.

To give a photo of a surface the same maps, see [texture maps](texture-maps.md).
