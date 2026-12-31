# Turn a photo into an oil painting

`image.convert.oil-painting` paints a photo with opaque layers of paint. Broad strokes lay down the
main colours, medium strokes cover them, and smaller strokes restore details where the painting
differs most from the photo. The strokes follow the contours of the picture and stop at strong colour
boundaries, so neighbouring colours stay separate. Each stroke carries its own paint and leaves
bristle marks. Lighting makes the raised paint and ridges visible, and a woven canvas shows through.

```bash
cw run image.convert.oil-painting photo.jpg -o oil-painting.png
cw run image.convert.oil-painting portrait.jpg --style portrait --canvas fine -o portrait-oil.png
cw run image.convert.oil-painting landscape.jpg --style expressive --impasto 0.8 --light top-right -o expressive.png
cw run image.convert.oil-painting photo.jpg --style palette-knife --direction diagonal --canvas coarse -o knife.png
cw run image.convert.oil-painting cutout.png --background canvas -o cutout-on-canvas.png
```

| Setting | Default | What it does |
|---|---|---|
| `style` | `classic` | `classic`: balanced curved strokes. `portrait`: smaller strokes that keep faces and small features. `expressive`: long sweeping strokes. `palette-knife`: broad strokes with flat ends. |
| `brush` | `0.5` | From `0` (small strokes) to `1` (broad strokes). The size is relative to the picture. |
| `detail` | `0.5` | How many smaller strokes restore details. `0` skips the finest layer. |
| `impasto` | `0.5` | Strength of the light on raised paint. `0` turns this lighting off. |
| `direction` | `follow` | `follow` follows contours. Other choices are `horizontal`, `vertical`, `diagonal` (rising to the right) and `cross-diagonal` (falling to the right). |
| `light` | `top-left` | Direction of the light on the paint: `top-left`, `top-right`, `bottom-left` or `bottom-right`. |
| `vibrance` | `0.6` | `0` gives a grey painting, `0.5` keeps the original colours and `1` makes them more vivid. |
| `canvas` | `linen` | `none`, `fine`, `linen` or `coarse`. |
| `canvas_strength` | `0.5` | Visibility of the weave; `0` turns it off. |
| `background` | `preserve` | `preserve` keeps the original transparency. `canvas` composites transparent parts onto an opaque warm canvas. |
| `seed` | `0` | A whole number from 0 to 9999. The same input and settings always give the same result. |

The result is a PNG with the same dimensions as the upright input. Photos stored sideways are turned
using their orientation tag. Colour profiles and print resolution are kept. A 16-bit or floating-point
input produces a 16-bit PNG; other inputs produce an 8-bit PNG. Fully transparent pictures are refused,
and colours hidden under fully transparent pixels do not affect the painting.

## Choosing another art effect

- `image.convert.watercolor` makes translucent washes with pigment gathered at their edges on paper.
- `image.convert.pencil-sketch` draws graphite, charcoal or coloured-pencil lines.
- `image.convert.coloring-page` makes outlines to colour by hand.
- `image.convert.paint-by-numbers` divides the picture into numbered regions of a limited palette.

## Limits

The strokes are drawn on a copy at most 1200 pixels on its longer side, then returned at the original
size. Canvas weave is drawn at the original size. On very small pictures the weave fades out because
there are not enough pixels to show it. For an animation or a file with several pages, only the first
picture is painted and a warning is returned. Reading 16-bit colour PNG takes longer on very large files.
