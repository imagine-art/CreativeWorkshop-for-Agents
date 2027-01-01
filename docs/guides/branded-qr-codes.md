# Make a QR code in your brand's style

Put the link in a text file, and add your logo and your colour.

```sh
bin/cw run design.code.qr-branded link.txt --logo logo.svg --dark "#14532d" -o code.svg
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

The result is a drawing that stays sharp at any size. An SVG logo stays a drawing
too. A PNG, JPG or WebP works as well. For a poster, take one with 1000 pixels or
more. If you need a picture instead of a drawing:

```sh
bin/cw run vector.render.raster code.svg -o code.png
```

What you can change:

- `dots`: `rounded` joins the small squares that touch, `round` makes separate
  dots, `square` is the plain look.
- `corners`: the shape of the three large marks. `square` is the safest. `rounded`
  was read as well by four scanners that many apps use, but the basic one in OpenCV
  missed half of them. `round` was also missed by one of the four.
- `dark`, `dark_end` and `corner_color`: the colour of the dots, a second colour
  that they fade to, and a colour of its own for the large marks.
- `light`: the colour behind the code, or `transparent`.
- `logo_size`: the longer side of the logo, as a percentage of the code's width.

## Why it still scans

- A scanner can repair a code that is partly hidden. The logo uses up half of that
  at most, and dirt or glare have the rest. Where a logo needs more room, the code
  gets more squares. If that is not enough, you are told the largest size that works.
- Colours that are too weak for a camera are refused, with the nearest shade that
  works. So are corner marks that are much paler than the dots.
- The finished code is read back when it is sharp, small and out of focus. One that
  does not give your exact text is not handed over.

## Before you print

- Scan the printed proof with two or three phones, at the size and the distance
  that people will use. About 2 cm is the smallest size that phones read well at
  arm's length, and a poster needs about a tenth of the distance.
- Leave the empty edge around the code. On a dark page, keep its light square.
- Scanners in shops often use red light, in which red, orange and pink dots cannot
  be seen. For tickets and vouchers, take a dark green, a dark blue or black.
- A shorter link gives larger squares, which are easier to scan.

For a plain code, use `design.code.qr`. For a whole list of codes, use
`design.code.qr-batch`.
