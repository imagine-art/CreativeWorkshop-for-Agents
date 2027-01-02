# Make variations of a picture

```sh
bin/cw run image.generate.variation photo.jpg -o other.png
bin/cw run image.generate.variation photo.jpg --seed 1 -o another.png
bin/cw run image.generate.variation photo.jpg --change little --description "at sunset" -o sunset.png
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

You get a new picture with the same subject, kind of place, style and colors, seen in another way. Use it to get more
pictures for a mood board, or alternatives to a design. Each seed gives another variation, so run it with `--seed 1`,
`--seed 2` and so on for as many as you want.

The first run downloads about 5.2 GB, the same files as for [making a picture from a description](picture-from-description.md).
After that everything stays on your computer.

| Setting | Default | What it changes |
| --- | --- | --- |
| `change` | `more` | `more` gives another viewpoint, framing and arrangement. `little` keeps the framing and changes the details. |
| `description` | | What may be different, such as `at sunset` or `in winter`. |
| `longest` | 1024 | The longer side of the new picture in pixels, also when the given picture is smaller. It comes out in the proportions of the given picture, with at most about a million pixels and at least 256 on the shorter side, so a long narrow picture can come out longer. Pictures more than six times as long as they are wide are refused. |
| `quality` | `quick` | `fine` takes about twice as long and gets more details right. |
| `seed` | 0 | Another number gives another variation. |

I tried it on four photos without people that I had not used while building it (a bedroom, vegetables, a phone, a road
under a bridge) and on a simple flat drawing, each with two seeds of `more` and one of `little`, and twice with a
description. With `more`, all four photos came out as new pictures of the same subject: the phone from another angle, the
vegetables in another arrangement, the room and the road from another place. With `little`, they stayed close to the
original. The drawing changed hardly at all, even with `more`: a picture with so little in it leaves the model little to
vary. With the description `in winter`, it got snow, snowy trees and white mountains, and the bedroom `at night` became a
dark room lit by its candle. Writing in a picture, such as the road signs, comes out garbled.

On a laptop graphics chip (NVIDIA RTX 3050, 4 GB), most variations of 1024 pixels took 17 to 31 seconds, and some about
100 seconds. Without a graphics chip, count several minutes.

## Good to know

- The new picture is made by AI, and its file says so. Do not pass it off as a real photo, above all when it shows a person.
  A variation of a photo of a real person is a made-up picture of that person.
- See-through parts of the given picture become white.
- What your computer needs is in the [other guide](picture-from-description.md#what-it-needs).
