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

## How it differs from nearby tools

- `image.convert.coloring-page` produces clean, even-width pure black outlines on white paper with zero shading, designed to be printed and coloured in. `image.convert.pencil-sketch` preserves continuous tonal shading, directional pencil hatching, paper grain and optional coloured-pencil pigment.
- `image.filter.edge-detect` returns raw high-contrast edge maps (white edges on black) for vision pipelines rather than a shaded drawing.
- `image.convert.paint-by-numbers` quantises the photo into flat numbered colour regions with a paint key.
