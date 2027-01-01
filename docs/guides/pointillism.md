# Pointillism

`image.convert.pointillism` turns a photo into a Seurat-style pointillist painting. The picture is built from
coloured paint dots and dabs laid on a canvas. The dabs sit on a jittered, staggered layout, so no rows line up
like a printing screen, and each dab is a slightly irregular oval whose size changes from dab to dab, with a
soft lighter ridge of thick paint. The canvas, a warm woven ground by default, shows in the gaps between dabs.

```bash
cw run image.convert.pointillism photo.jpg -o pointillism
cw run image.convert.pointillism photo.jpg --palette photo -o photo-colours
cw run image.convert.pointillism portrait.jpg --dot-size 6 --density 0.8 -o fine
cw run image.convert.pointillism landscape.jpg --dot-size 14 --canvas "#f7f3ea" -o large-dabs
```

The result is `<name>.image.png` (or the file you name with `-o`), the same size as the upright photo.

## Settings

| Setting | Default | Meaning |
|---|---|---|
| `dot_size` | `0` | Typical diameter of a paint dab in pixels, up to 80. `0` chooses a size from the picture, about 1/110 of its longer side. |
| `density` | `0.5` | How closely the dabs are packed: `0` leaves more canvas between them, `1` packs them tightly. |
| `palette` | `divisionist` | `divisionist` paints pure hues that the eye mixes, with small touches of colour in neutral areas. `photo` keeps the colours of the photo, with small changes of tone from dab to dab. |
| `canvas` | `#f2ead8` | Colour of the canvas showing between the dabs, as hex. |

## Divisionist colour

The divisionists, Seurat among them, placed small touches of pure colour side by side instead of mixing paint
on the palette, so that the eye blends them. With `palette: divisionist` each dab takes the colour under it,
pushed towards a stronger chroma, and its hue is turned a little one way or the other, so neighbouring dabs
differ while the area still reads as the colour of the photo. Grey and near-grey areas get small touches of
colour. With `palette: photo` each dab keeps the photo colour.

## How it differs from other dot and art effects

- `image.filter.dither` and the open halftone pull request (#641, `image.effects.halftone`) place dots on a regular screen or grid, where the dot
  size or spacing follows the tone, usually in one or a few inks. Pointillism dabs are jittered, staggered,
  varied in size independently of tone, irregular in outline, and each has its own painted colour.
- `image.convert.screen-print` separates a picture into flat ink films for printing screens.
- `image.filter.pixelate` replaces blocks of pixels with their average colour; there are no dabs or canvas.
- `image.composite.photo-mosaic` builds the picture from many small photos, not from paint dabs.
- `image.convert.pencil-sketch`, `image.convert.watercolor`, `image.convert.oil-painting`,
  `image.convert.cartoon`, `image.convert.coloring-page`, `image.convert.linocut` and stained glass draw
  pencil lines, washes, brush strokes, flat cartoon colours, outlines, carved ink or leaded glass pieces.
  None of them paints the picture as separate dots of colour on a canvas.

## Limits

Transparent parts of a cut-out stay bare canvas. Translucent parts are painted with dabs of the same
translucency, so they stay visible over the canvas. A fully transparent picture is refused. Pictures with very
small dots can need very many dabs; past 400,000 dabs the dots are made larger and a warning is returned.
The result is an 8-bit PNG. Colour profiles and print resolution are kept.
