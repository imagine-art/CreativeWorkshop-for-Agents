# Make a paper box in your size

```sh
bin/cw run document.generate.paper-box pattern.png --width 60 --depth 35 --height 90 -o box.pdf
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

The sizes are for the inside, in millimetres, so measure what goes in and add one
or two. `--style lid` makes a flat box with a lid that goes over it, on two pages.

| Setting | Default | What it changes |
| --- | --- | --- |
| `picture` | `wrap` | `front` puts the picture on the front and the back, or on the top of the lid. |
| `picture_fit` | `fill` | `whole` shows all of it, for a logo. |
| `color` | white | Colour of the parts without a picture. |
| `paper` | `auto` | A4, or A3 when the box needs it. A shop can print A3. |
| `thickness` | 0.3 | Thickness of the card. A thicker card needs more room in the folds. |

1. Print at 100%, without "fit to page", on card of 200 to 300 g/m².
2. Cut along the solid line.
3. Draw a blunt knife along the dashed lines with a ruler, then fold with the
   picture on the outside.
4. Glue the white strips to the inside of the wall they meet. The bottom of a
   carton holds by its flap; for something heavy, glue it too.

With `wrap`, the middle of the picture is the middle of the front, and its two ends
meet at the middle of the back. A wide picture or a pattern suits it best.
