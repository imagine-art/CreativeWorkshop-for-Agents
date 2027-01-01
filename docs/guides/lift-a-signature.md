# Lift a signature off paper

Sign a sheet of white paper, photograph it from above and get the signature alone
on a transparent background, cropped, to put on a letter, a contract or a picture.
The same works for a stamp, a handwritten note or a pen drawing.

```sh
bin/cw run image.background.signature signature.jpg -o signature.png
```

On Windows, use `bin\\cw.cmd` instead of `bin/cw`.

| Setting | Default | What it changes |
| --- | --- | --- |
| `color` | `keep` | `keep` gives the ink its own colour. `black`, `blue` or a colour such as `#1f3a93` paint every stroke one clean colour. |
| `lines` | `false` | `true` takes out straight lines longer than half the photo, such as lined paper or a form's signing line, and keeps the strokes that cross them. A straight underline that long goes too. |
| `crop` | `true` | `false` keeps the size of the photo, with the ink where it was. |
| `margin` | `16` | Transparent pixels kept around the ink when cropping. |
| `sensitivity` | `0.5` | Raise it for light pencil, lower it to leave out smudges. |

How the ink comes off:

- The paper is found under every stroke, shadows and all, so a signature half in
  the shade of your phone comes out as solid as the half in the light, and blue,
  red or grey ink keeps its colour.
- The edges of the strokes stay soft and see-through, as on paper, and the
  colour of the ink is carried out under them, so the signature shows no pale
  rim on a dark or coloured page.
- Specks of dust are left out; the dot over an i stays.
- Table, floor or cloth around the paper is left out, also where it reaches the
  edge of the photo.
- You can crop or recolour a dark signature on a transparent background.
  The tool checks for ink against white, so white ink will disappear.
- A photo taken with the phone turned is used the way your phone shows it, and
  its colour profile stays.

For the cleanest result, sign with a pen that writes dark, photograph in even
daylight, and let the paper fill most of the picture. If nothing is found, the
run says so instead of returning an empty picture.
