# Make a normal map from a photo

```sh
bin/cw run image.analyze.normals room.jpg -o room-normal.png
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

A normal map says for every point which way the surface faces. With it, a game engine, Blender or a
compositing program can light a photo again from another side. Blue faces you, red faces right and
green faces up. The map is as large as the photo, and see-through parts stay see-through.

| Setting | Default | What it changes |
| --- | --- | --- |
| `detail` | normal | `fine` shows smaller shapes, with a little more noise. It takes about twice as long. On smooth, round things it can leave a fine weave that shows in strong light. |
| `green` | up | `up` for Blender, Unity and Godot, `down` for Unreal and other DirectX programs. |

Load the map as data, not as colour: "Non-Color" in Blender, "Normal map" in Unity.

The first run downloads a model of about 415 MB. After that everything stays on your computer.

## How exact it is

Measured on 60 photos whose surfaces were scanned with a laser: indoors, half of all points are
within 9 degrees and nine out of ten within 30. Outdoors, half are within 21 degrees. Edges of
leaves, hair and thin things can have a few wrong points. A very long, thin picture,
such as a panorama, gets little detail: cut it into pieces first.

The sky has no surface, so its colours mean nothing. Cut the sky out first, or leave it out when
you light the photo.

A photo takes about half a minute on a laptop, `fine` about 50 seconds. It needs about 1.5 GB of memory, `fine`
about 2.2 GB, and more for photos over 50 megapixels.

For a flat texture such as bricks or cloth, use `material.texture.maps`. It finds the small bumps,
which this does not.

Of an animated picture, only its first frame is used. A separate poster in an animated PNG is skipped.
