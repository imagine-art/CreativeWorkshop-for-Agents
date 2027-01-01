# Turn a photo into a pencil sketch

`image.convert.pencil-sketch` turns a photo or illustration into a realistic hand-drawn graphite, charcoal or coloured pencil sketch with tonal shading, directional cross-hatching and sketchbook paper grain.

```bash
cw run image.convert.pencil-sketch photo.jpg -o sketch.png
cw run image.convert.pencil-sketch portrait.jpg --style charcoal --shading 0.75 --paper warm -o charcoal.png
cw run image.convert.pencil-sketch flowers.jpg --style colored --color_strength 0.8 --paper textured -o colored.png
```

## Settings

| Setting | Values | Default | What it does |
| --- | --- | --- | --- |
| `style` | `graphite`, `charcoal`, `colored` | `graphite` | `graphite` draws fine HB/2B pencil tones; `charcoal` uses bolder, darker, softer strokes; `colored` keeps muted coloured-pencil hues over the shading. |
| `stroke` | `0` to `1` | `0.55` | Strength of contour lines and edge accents. `0` leaves pure soft tonal shading; `1` draws dark crisp pencil outlines. |
| `shading` | `0` to `1` | `0.55` | Amount of tonal shading and directional cross-hatching in midtones and shadows. `0` keeps a light contour sketch; `1` adds rich layered hatching. |
| `paper` | `none`, `smooth`, `textured`, `warm` | `textured` | Paper surface behind the drawing: flat white, fine grain, cold-press sketchbook tooth, or warm cream sketchbook paper with tooth. |
| `color_strength` | `0` to `1` | `0.65` | Saturation of coloured-pencil pigment when `style` is `colored`. |

## What the output looks like

- **Contours with tonal depth**: Multi-scale colour-dodge outlines follow both brightness and colour boundaries, so adjacent shapes of similar lightness still keep a crisp pencil line.
- **Directional hatching**: Midtones receive diagonal graphite strokes and deep shadows add cross-hatching, blended smoothly with soft shading.
- **Sketchbook paper tooth**: On `smooth`, `textured` and `warm` paper, light strokes break up across the raised paper grain while heavy strokes fill the valleys.
- **Phone photos and cutouts**: Sideways EXIF-rotated photos are turned upright before sketching. Transparent areas become paper, and cutouts keep a soft pencil edge.

A fully transparent image stops with an error. A flat single-colour image or a tiny photo (under 128 pixels) still renders cleanly and records a warning in `props.warnings`.

## Light and pale colours with coloured pencil

Coloured pencil uses muted pigment. Light hues, even a fully saturated one such as yellow, and pale hues such as light pink and light green come out very soft, close to the colour of the paper. Dark hues, and saturated hues with a darker tone such as red and blue, keep stronger colour and more visible hatching.

This example uses a transparent background and no paper texture. The centre values in the table are RGB values.

```sh
bin/cw run image.convert.pencil-sketch docs/guides/pencil-sketch/light-colours-input.png --style colored --color_strength 0.65 --paper none -o light-colours-output.png
```

**Input**

![Input swatches: yellow, pale pink, pale green, red, blue and dark blue](pencil-sketch/light-colours-input.png)

**Coloured-pencil output**

![Coloured-pencil result: very soft yellow and pale colours, with stronger red and blue](pencil-sketch/light-colours-output.png)

| Swatch, left to right | Input RGB | Output centre RGB |
| --- | --- | --- |
| Yellow | 255, 255, 0 | 254, 254, 223 |
| Pale pink | 255, 190, 210 | 245, 235, 238 |
| Pale green | 190, 240, 190 | 245, 252, 245 |
| Red | 220, 30, 30 | 190, 141, 141 |
| Blue | 0, 0, 255 | 105, 105, 163 |
| Dark blue | 20, 35, 120 | 138, 146, 191 |

The transparent background becomes white paper regardless of the hidden colour stored in fully transparent pixels. Shaded areas vary across each swatch, so the table lists only the centre of each one.

## How it differs from nearby tools

- `image.convert.coloring-page` produces clean, even-width pure black outlines on white paper with zero shading, designed to be printed and coloured in. `image.convert.pencil-sketch` preserves continuous tonal shading, directional pencil hatching, paper grain and optional coloured-pencil pigment.
- `image.filter.edge-detect` returns raw high-contrast edge maps (white edges on black) for vision pipelines rather than a shaded drawing.
- `image.convert.paint-by-numbers` quantises the photo into flat numbered colour regions with a paint key.
