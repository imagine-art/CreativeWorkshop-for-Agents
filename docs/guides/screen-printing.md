# Make films for a screen print

`image.convert.screen-print` separates artwork or a photo into the films for a T-shirt, tote bag or poster: one black page per ink colour. Try it from the repository root.

```sh
bin/cw run image.convert.screen-print examples/landscape.png --width 200 -o poster.zip
bin/cw run image.convert.screen-print examples/landscape.png --width 200 --garment "#1b1b1f" --colors 5 -o dark-shirt.zip
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

## What is in the ZIP

- `films.pdf`: one page per ink in printing order, black where the ink goes. Print it at 100 % on transparent film.
- `preview.png`: the expected print on the colour of the garment, dots included.
- `inks.csv`: the inks in printing order, with the area each one covers and its screen angle.

## Inks

The inks are picked from the picture. Flat artwork gets one ink per colour. A photo gets up to `colors` inks that together mix the other colours. To use inks you own, list them: `--inks "#ffffff,#d42a2a,#1d3557"`. Light inks print first and dark ones last.

Set `garment` to the colour of the fabric. It is used as a colour of its own, so black areas on a black shirt need no ink. On dark fabric a white base goes below the light inks, because they would look dull without it. Cure that base briefly before the next colour.

## Shades

- `solid`: every spot gets one ink, with sharp outlines. Best for logos.
- `dots`: halftone dots, each ink at its own angle. Choose `lines` to suit the screen: a mesh of 200 threads per inch holds about 40 to 50 lines.
- `grain`: small scattered squares that never overlap. They cannot form stripes, and suit soft photos. The squares are not made smaller for `dot_gain`.

See-through parts of the picture print as lighter dots in the same ink. `solid` prints them at full strength and says so.

Dots grow when the ink is pressed into the fabric. The films hold smaller dots to make up for that. If a test print looks too dark, raise `dot_gain`. Set it to 0 if the program that prints the films already corrects this.

## Lining up the screens

All pages have the same four marks in the same place. When the marks lie on top of each other, so do the colours. `trap` lets a solid ink run a little under its darker neighbour, and `choke` keeps the white base from peeking out. Use larger values for a press that shifts.

## What to look out for

The preview is a calculation. Ink, mesh and fabric change the result, so print one test piece first. The inks are treated as opaque, as most shirt inks are. Transparent inks look darker where they overlap. A plain colour around the artwork is left out unless you add `--background print`. SVG artwork has to be turned into a picture first with `vector.render.raster`.
