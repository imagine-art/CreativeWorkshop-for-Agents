# Make a colour transparent

Turn the white behind a logo, a drawing, a scan or a sticker into transparency,
with soft edges that leave no pale rim on a dark page.

```sh
bin/cw run image.background.color-to-transparent logo.png -o logo-clear.png
bin/cw run image.background.color-to-transparent sticker.jpg --area outside -o sticker.png
bin/cw run image.background.color-to-transparent sprite.png --color "#00ff00" -o sprite-clear.png
```

On Windows, use `bin\\cw.cmd` instead of `bin/cw`.

| Setting | Default | What it changes |
| --- | --- | --- |
| `color` | `white` | The colour to remove: `white`, `black` or a colour such as `#00ff00`. |
| `area` | `everywhere` | `everywhere` or `outside`, see below. |
| `tolerance` | `0.02` | How close to the colour still counts as the colour, from 0 to 1. Raise it for a noisy JPEG or an off-white scan. |
| `solid_at` | `1.0` | How far from the colour a pixel is fully solid. Lower it if light parts of the subject look see-through. |

Choose the `area`:

- `everywhere` treats the whole picture as if it were painted over the colour.
  It suits black or strongly coloured ink, line art and text, also inside
  closed shapes such as the middle of an O. A shade between the colour and a
  solid one becomes partly see-through: mid grey on white becomes
  half-transparent black. On the old background the picture looks as before.
- `outside` removes only the background that touches the edge of the picture.
  White inside the subject, such as the white of an eye, stays, and pale or grey
  subjects stay solid. Only the two pixels along the outline are softened.
  Background closed in by the subject, such as the middle of an O, stays too.

Good to know:

- This removes one plain colour. For a photo of a person or an object on a busy
  background use `image.background.remove`, and for a signature photographed on
  paper use `image.background.signature`.
- Soft shadows on the background become partly see-through with `everywhere`.
  With `outside` they stay, unless `tolerance` covers them.
- PNG, JPEG, WebP, BMP and TIFF are read. GIF is not; save it as PNG first.
- The result is a PNG of the same size. A 16-bit picture stays 16-bit, and
  transparency it already had stays. The colour profile of a JPEG or PNG stays.
- A JPEG taken with a phone turned comes out the way the phone shows it. Other
  details stored with a photo, such as the camera and place, are not copied.
- Animated pictures and files with several pages are refused, so that no frame
  is lost silently. The most is 100 million pixels.
