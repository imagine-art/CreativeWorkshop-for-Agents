# Turn a photo into a watercolor painting

`image.convert.watercolor` turns a photo or illustration into a watercolor painting: broad, translucent colour washes, pigment that gathers where colours meet, and the grain of watercolour paper. It works offline on the CPU. Try it from the repository root.

```sh
bin/cw run image.convert.watercolor photo.jpg -o watercolor.png
bin/cw run image.convert.watercolor landscape.jpg --style wet --wash 0.8 --border faded -o loose.png
bin/cw run image.convert.watercolor portrait.jpg --style detailed --paper warm -o portrait-painting.png
bin/cw run image.convert.watercolor cutout.png --background paper -o on-paper.png
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

## Settings

| Setting | Values | Default | What it does |
| --- | --- | --- | --- |
| `style` | `classic`, `wet`, `detailed` | `classic` | `classic` makes balanced washes. `wet` makes broader, softer washes with more bleeding. `detailed` keeps more small features, such as eyes and fur. |
| `wash` | `0` to `1` | `0.5` | Size of the washes and variation of pigment within them. |
| `edges` | `0` to `1` | `0.5` | Pigment gathered where colours meet. The gathered pigment uses the colours of the washes; there are no black outlines. `0` turns it off. |
| `vibrance` | `0` to `1` | `0.5` | `0` gives a grey painting, `0.5` keeps the original colours and `1` makes them more vivid. |
| `paper` | `none`, `smooth`, `cold-press`, `rough`, `warm` | `cold-press` | No texture, fine paper, medium watercolour paper, coarse paper, or warm cream paper. |
| `background` | `preserve`, `paper` | `preserve` | Keep the transparency of a cutout, or put it on opaque paper. |
| `border` | `full`, `faded` | `full` | Paint to every edge, or fade irregularly near the border. |
| `seed` | `0` to `9999` | `0` | Change the pattern of the washes and paper. The same settings and seed always give the same result. |

## What the output looks like

- **Clean colours**: The picture is simplified only within neighbouring areas of similar colour. Red beside green stays red beside green instead of mixing into brown or grey. Highlights stay light, and white stays white on white paper.
- **Paper and pigment**: Pigment settles unevenly across the paper grain. The pattern scales with the size of the picture.
- **The same size**: The PNG has the width and height of the photo as it is shown, and keeps its print resolution. A phone photo stored sideways is turned upright first. An embedded RGB colour profile is kept.
- **Cutouts**: Transparent and partly transparent pictures keep their alpha channel by default. Colours hidden under completely transparent pixels are ignored. With `--background paper`, transparent parts become paper. A fully transparent picture stops with an error.
- **Faded borders**: With `--border faded`, the paint fades into paper. If the picture keeps its transparency, the border fades into transparency instead.
- **16-bit pictures**: 16-bit and floating-point pictures are read and saved as 16-bit PNG, including colour and alpha. Other pictures give an 8-bit PNG.
- **CMYK**: CMYK pictures are converted to RGB before painting.

A picture of one flat colour is painted as one wash, and a very small picture is painted at its own size; both return a warning in `props.warnings`. For an animation or a file with several pages, choose one still frame or page before painting.

To keep the picture responsive on large photos, the main washes are worked out on a copy whose longer side is at most 1200 pixels. The paper grain is added at the full output size, which keeps the original dimensions. This is a filtered rendering of the photo: it does not invent new brush strokes or change the composition.

## How it differs from nearby tools

- `image.convert.coloring-page` draws black outlines on white paper, for colouring by hand. Watercolor is a finished colour painting.
- Pencil drawings show graphite, charcoal or coloured-pencil strokes and hatching. Watercolor uses continuous translucent washes, with no hatching.
- `image.convert.paint-by-numbers` divides the picture into a limited palette of flat numbered areas with a paint key. Watercolor keeps continuous colours and has no numbers or outlines.
- `image.convert.screen-print` separates a picture into a few layers of printing ink.
- `image.filter.denoise` cleans noise while keeping the photo looking like a photo.
