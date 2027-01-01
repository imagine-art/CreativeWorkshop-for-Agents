# Split tone shadows and highlights

`image.adjust.split-tone` tints the shadows and highlights of a photo with
separate colours, a standard film colour-grading technique that preserves
natural midtones and exposure.

```sh
bin/cw run image.adjust.split-tone photo.jpg -o graded.png
bin/cw run image.adjust.split-tone portrait.jpg --preset golden-hour --balance -0.25 -o warm.png
bin/cw run image.adjust.split-tone night.png --preset custom --shadow_color "#102a43" --highlight_color "#ffd166" --shadow_strength 0.6 --highlight_strength 0.4 -o night-graded.png
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

- `preset`: pick a film look (`teal-orange`, `warm-cool`, `golden-hour`,
  `moonlight`, `vintage-fade`, `noir-cyan`) or `custom` to set your own
  `shadow_color` and `highlight_color`.
- `shadow_strength` and `highlight_strength`: control each tint independently
  from `0` (neutral) to `1` (full soft-light tint).
- `balance`: shifts the transition between shadows and highlights. Negative
  values push the split darker so more midtones take the highlight colour;
  positive values push it brighter so more midtones take the shadow colour.
- `preserve_luminance`: keeps each pixel's original brightness so colour
  grading does not crush shadows or wash out highlights. Turn it off if you
  want the tint colours to also shift contrast.

Transparency, EXIF orientation, print resolution and embedded RGB colour
profiles are preserved.
