# Make a paint-by-numbers page from a photo

`image.convert.paint-by-numbers` turns a photo or drawing into areas of flat colour. Each area gets an outline and a number, and the paints are listed below the picture. Try it from the repository root.

```sh
bin/cw run image.convert.paint-by-numbers photo.jpg -o page.svg
bin/cw run image.convert.paint-by-numbers photo.jpg --show finished -o finished.svg
bin/cw run recipes/image/photo/paint-by-numbers.yaml photo.jpg -o page.pdf
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

The first command makes the page to paint. The second shows how it will look, with the same settings, so you can check before you print. The third makes a PDF of the page.

## Easier or finer

- `--smallest-area` decides how small an area can be: its widest place has to be this many millimetres wide. Smaller ones join the area beside them that they resemble and touch most. The default of 5 suits a brush. Use 12 or more for small children. With 3 the page shows a lot more detail, but the smallest numbers are only about 1 mm high. On a large page the limit is never less than a 200th of `--size`.
- `--colors` is the most paints to use. Colours that look the same become one, so the page can need fewer.
- `--size` is the length of the longer side in millimetres. The list of paints comes below it. With the default of 200 both fit on a sheet of A4 or US Letter. For a canvas use its own size and print the list separately, for example `--size 500 --key false`.

An area with a narrow neck can have a number on each side of it.

Print at 100% or "actual size" to keep these sizes.

## The paints

Number 1 is the lightest paint. The code next to each number, such as `#D9B481`, is its colour on a screen: a paint shop can often match it, or you can mix the paint by eye. Painted colours always look a little different.

Lines and numbers are pale grey, so that paint covers them. `--key false` leaves the list of paints out.

## Which photos work best

Choose one with a clear subject and good light. Thin things, such as whiskers, wires and lettering, are narrower than a brush and disappear, unless the page is large. To paint only a person or a pet, take the background out first with `image.background.remove`: see-through parts become white, and white counts as a paint.
