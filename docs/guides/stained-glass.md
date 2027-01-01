# Turn a photo into stained glass

`image.convert.stained-glass` turns a photo into a stained-glass window. It divides the picture into glass
pieces that follow the shapes and colours of the photo, fills every piece with one colour taken from the photo,
and draws dark lead lines between the pieces. The edges of the pieces are smoothed into flowing curves, and small
islands that would become blobs of lead join the piece around them. Each pane is slightly darker next to the lead,
like light passing through real glass. The same input and settings always give the same result.

```bash
cw run image.convert.stained-glass photo.jpg -o stained-glass.png
cw run image.convert.stained-glass photo.jpg --style mosaic -o mosaic.png
cw run image.convert.stained-glass portrait.jpg --style bold --came bronze -o bold-bronze.png
cw run image.convert.stained-glass flower.jpg --style cathedral --vibrance 0.8 -o cathedral.png
cw run image.convert.stained-glass photo.jpg --pieces 500 --lead thin -o detailed.png
cw run image.convert.stained-glass cutout.png --background white -o cutout-on-white.png
```

| Setting | Default | What it does |
|---|---|---|
| `style` | `classic` | `classic`: balanced glass pieces. `mosaic`: many small pieces with thin lead. `bold`: a few large pieces with thick lead. `cathedral`: rich, deep colours. |
| `pieces` | `220` | A whole number from 12 to 2000. About how many glass pieces to make; more pieces keep more detail. A small picture may get fewer. |
| `lead` | `medium` | `none`, `thin`, `medium` or `thick`. The width grows with the size of the picture. |
| `came` | `black` | Colour of the lead lines: `black`, `dark` grey or warm `bronze`. |
| `vibrance` | `0.6` | `0` gives grey glass, `0.5` keeps the photo's colour strength and `1` makes the glass more vivid. |
| `background` | `preserve` | `preserve` keeps the original transparency. `white` puts transparent parts onto an opaque white background. |

The result is an 8-bit PNG with the same dimensions as the upright input. Photos stored sideways are turned
using their orientation tag. Colour profiles and print resolution are kept. Translucent pixels also become glass pieces and keep their transparency.
Colours hidden under fully transparent pixels do not affect the result; fully transparent pixels stay clear.
On a cut-out, a lead line follows the outline of the visible shape.
The props of the result list the number of pieces, their colours, the lead width and any warnings.

## Choosing another art effect

- `image.convert.coloring-page` makes black outlines on white paper for colouring by hand.
- `image.convert.paint-by-numbers` makes a numbered page with a colour key.
- `image.convert.screen-print` separates a picture into films for screen printing.
- `image.composite.photo-mosaic` builds a picture out of many small photos.

## Limits

Pictures longer than 900 pixels are analysed on a reduced copy, and the pieces and lead lines are then drawn at
the original size, so very small details may disappear. Large areas of one colour are still divided into several
glass pieces, as in a real window. An opaque picture of a single flat colour becomes one pane without lead lines
and returns a warning. Animations and files with several pages are rejected; choose one still picture before converting. A 16-bit input is saved as an 8-bit PNG.
