# Extend a picture beyond its edges

```sh
bin/cw run image.generate.outpaint photo.jpg --aspect 16:9 -o wide.png
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

The picture stays exactly as it is, in the middle of the result. Only the new area around it is made up. The first run
downloads about 5.2 GB, the same files as for [making a picture from a description](picture-from-description.md). After
that everything stays on your computer.

| Setting | Default | What it changes |
| --- | --- | --- |
| `left`, `right`, `top`, `bottom` | 25 | How much to add on each side, as a percentage of the picture's width or height. |
| `aspect` | | Proportions such as `16:9` or `1:1`. The picture is then extended evenly on two sides to reach them, and the four settings above are not used. |
| `description` | | What the new area should show, such as `a sandy beach`. By default it continues the scene. |
| `quality` | `quick` | `fine` takes about twice as long and gets more details right. |
| `seed` | 0 | Another number gives another version of the new area. |

On eight 640-pixel photos it had never seen (sky, harbour, kitchen, street, room), with a laptop graphics chip (NVIDIA RTX
3050, 4 GB), six were right on the first try and took 12 to 48 seconds. Two needed the second try, took about two minutes,
and came with the warning; on one of them a faint edge shows. Without a graphics chip, count several minutes.

## Good to know

- The tool checks its own result. When the model has moved the picture or left a hard line at its edge, it tries once more
  with other words and keeps the better one. If both show it, the result says so in a warning.
- The new area is drawn with about a million pixels in all. Around a large photo it is softer than the photo itself.
- The result is marked as edited by AI in its file. Do not pass off an extended photo as a real one, above all when it
  shows a person.
- See-through parts become white.
- What your computer needs is in the [other guide](picture-from-description.md#what-it-needs).
