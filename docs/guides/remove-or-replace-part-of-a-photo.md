# Remove or replace part of a photo

```sh
bin/cw run image.generate.inpaint photo.jpg --mask mask.png -o without.png
bin/cw run image.generate.inpaint photo.jpg --mask mask.png --description "a fried egg" -o egg.png
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

The mask is a black and white picture of the same size as the photo: white where something new should go, black where
the photo stays. Any picture editor can make one: paint over the thing on a new layer in white, fill the rest black, and
save it as a PNG. Transparent parts count as black.

Without a description, what is under the white area is removed and the scene goes on, as if it had never been there.
With one, the area shows what it says. Outside the white area and a narrow margin around it, the photo stays as it was:
pixel for pixel in an ordinary 8-bit photo. A photo with another color profile comes out in sRGB, a 16-bit one in 8 bits,
and see-through parts become white.

The first run downloads about 5.2 GB, the same files as for [making a picture from a description](picture-from-description.md).
After that everything stays on your computer.

| Setting | Default | What it changes |
| --- | --- | --- |
| `description` | | What the white area should show. Without it, what was there is removed. |
| `margin` | 8 | How many pixels around the white area may change too, fading into the photo, so that no edge shows. |
| `quality` | `quick` | `fine` takes about twice as long and gets more details right. |
| `seed` | 0 | Another number gives another version. |

I tried it on six photos without people that I had not used while building it, each 500 to 640 pixels wide. Two removals:
a toilet in a bathroom, and a large lit-up tree in a town square at night. Four replacements: a fridge became a wooden
cupboard, a painting a round mirror, a hot dog a banana, and a red bird was added to the leaves behind a giraffe. All six
did what was asked on the first try. Where the tree was, the model drew more of the building behind it. Under the banana, a
piece of the bun was left, because the white area did not cover all of it. On a laptop graphics chip (NVIDIA RTX 3050,
4 GB), each took 17 to 23 seconds. Without a graphics chip, count several minutes.

## Good to know

- Cover the whole thing, with some room to spare, shadow included. If a piece of it is left outside the white area, the
  model often draws it again.
- The model sees the white area with as much of the photo around it again, drawn with at most about a million pixels. A
  small area in a large photo keeps its detail; a very large area is softer than the rest of the photo, and so are areas
  far apart, which are drawn together. For those, fill one area at a time.
- The result is marked as edited by AI in its file. Do not pass off a changed photo as a real one, above all when it shows
  a person.
- What your computer needs is in the [other guide](picture-from-description.md#what-it-needs).
