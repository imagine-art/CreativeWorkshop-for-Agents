# Spray stencils

`image.convert.stencil` turns a picture into a sheet with holes: cut along the red lines, lay the sheet
on a wall, a box or a shirt, and spray.

```bash
bin/cw run image.convert.stencil logo.png -o stencil.zip --set width=300 --set bridge=3
```

Open `preview.png` first: dark is cut away, light stays. Then send `stencil.svg` to a cutting machine,
or print it at 100 percent and cut by hand. The black rectangle is the edge of the sheet.

## Settings worth knowing

- `bridge`: thin card tears below about 2 mm; thick film holds 1.5 mm.
- `cut: light`: for light artwork on a dark ground.
- `smallest`: raise it when a photo gives many crumbs.

## Limits

- `width` is the width of the picture as you see it, so a phone photo is turned upright first. The height follows from
  it; a sheet longer than 6 metres is refused.
- One colour. For several colours, make one stencil per colour from separate pictures.
- Photos are split into two tones at one level, so even lighting and a plain background work best.
- Bridges are straight and placed by shortest distance, not by taste: check the preview.
