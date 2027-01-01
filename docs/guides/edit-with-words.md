# Change a picture with words

```sh
bin/cw run image.generate.edit photo.jpg --instruction "Make it night, with light in the windows" -o night.png
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

The first run downloads about 5.2 GB, the same files as for
[making a picture from a description](picture-from-description.md). After that everything stays on your computer.

| Setting | Default | What it changes |
| --- | --- | --- |
| `instruction` | `Draw it as a watercolor painting` | What should change. |
| `longest` | 768 | The longer side of the result in pixels, from 256 to 1536. A picture is never made larger than it is, and a result has at most about a million pixels, such as 1024 × 1024 or 1248 × 832. |
| `quality` | `quick` | `fine` takes about twice as long and gets more details right. |
| `seed` | 0 | Another number gives another version of the same change. |

Instructions that worked well in a test with eight photos: "Make it winter, with snow on the trees and the ground",
"Remove the green post", "Paint the wall light blue", "Draw it as a watercolor painting".

## Get a good result

- Say one thing at a time, and name it clearly: "Change the red car to green" rather than "other color".
- Say what should stay when it matters: "Remove the cup. Keep the table as it is."
- Try another seed when the first version is not right.

## Good to know

- The whole picture is drawn again. Parts that should stay can change a little, above all faces, lettering and fine patterns.
- The result is marked as edited by AI in its file. Do not pass off a changed photo as a real one, above all when it shows
  a person.
- See-through parts become white.
- On a laptop, a photo 640 pixels wide took 10 to 30 seconds with an NVIDIA RTX 3050, and one of 512 pixels almost
  4 minutes with only the processor.
- What your computer needs is in the [other guide](picture-from-description.md#what-it-needs).
