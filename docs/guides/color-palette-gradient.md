# Generate a perceptual colour gradient palette

`color.palette.gradient` samples a smooth multi-stop colour gradient from 2 or more input palette colours using perceptual interpolation spaces (`oklch`, `oklab`, `lab`, `lch`, `hsl`, or `srgb`), gamut-mapped cleanly to sRGB with an optional CSS `linear-gradient(...)` string.

## Settings

| Setting | Type | Default | Description |
| --- | --- | --- | --- |
| `steps` | integer (3–64) | `9` | Number of evenly sampled gradient stops. |
| `space` | enum | `oklch` | Interpolation colour space (`oklch`, `oklab`, `lab`, `lch`, `hsl`, `srgb`). |
| `hue_method` | enum | `shorter` | Hue interpolation arc (`shorter`, `longer`, `increasing`, `decreasing`). |
| `easing` | enum | `linear` | Sample distribution curve (`linear`, `ease-in`, `ease-out`, `ease-in-out`). |
| `include_css` | boolean | `true` | Include a ready-to-use CSS `linear-gradient(90deg, ...)` string in the output JSON. |
