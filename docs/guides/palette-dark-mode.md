# Derive a dark-mode or light-mode palette

Use `color.palette.dark-mode` to adapt a brand or UI colour palette between light mode and dark mode in OKLCH perceptual colour space.

```sh
bin/cw run color.palette.dark-mode conformance/fixtures/palette/sample.palette -o dark.palette
bin/cw run color.palette.dark-mode dark.palette --direction to-light -o light.palette
```

- `direction`: `to-dark` (default) or `to-light`.
- `surface_lightness`: target OKLCH lightness for the background surface (default `0.16`).
- `min_contrast`: minimum WCAG 2.1 contrast ratio for non-surface colours against the theme surface (default `4.5`). A see-through colour is judged as it looks on that surface. When it cannot reach the ratio at its opacity, it comes as near as it can, and the run prints a warning.
- `desaturate`: softens accent chroma in dark mode to reduce glare (0 to 0.6, default `0.15`).
- `preserve_names`: keeps original swatch names and share weights when `true` (default).
