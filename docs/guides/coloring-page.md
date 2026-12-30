# Make a coloring page from a photo

`image.convert.coloring-page` turns a photo or a drawing into a page to colour in: black outlines of one even width on white paper, with no shading and no grey. Try it from the repository root.

```sh
bin/cw run image.convert.coloring-page photo.jpg -o page.png
bin/cw run image.convert.coloring-page photo.jpg --detail low --lines bold -o for-kids.png
bin/cw run image.convert.coloring-page photo.jpg --page a4 -o a4-page.png
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

The first command keeps the size of the photo. The second suits small children: only the main shapes, drawn with thick lines. The third puts the picture in the middle of an A4 sheet at 300 dots per inch, with a 12 mm white margin, ready to print. Use `--page letter` for US Letter. The page turns to landscape for a wide picture.

To print several pages in one PDF, make the pages first and then join them with `image.convert.pdf`.

## Less or more to colour

- `--detail low` keeps the outline of the subject and its large parts. `medium`, the default, adds eyes, folds and petals. `high` also keeps smaller marks such as fur and patterns, for older children and adults.
- Busy areas, such as grass, gravel or a crowd of leaves, would turn into a tangle of short lines. There, only the strongest edges are drawn, such as the outline of a dog standing on the grass, and the rest is left plain to colour.
- Specks and very short strokes are dropped. A line that stops just short of another is joined to it, so that the areas close. Areas too small to colour, such as a pupil, are filled black.
- Two colours that are equally light, such as a red apple on a green leaf, still get a line between them, because the outlines are found in colour as well as in brightness.

## The lines

- `--lines` sets the width of every line: `thin` is a 600th of the picture's longer side, `medium` a 350th and `bold` a 200th, and never under 2 pixels. On an A4 page that is about 0.5, 0.8 and 1.4 mm.
- The page is a grayscale PNG. Lines are pure black with soft edges, the paper pure white, so it prints crisply on any printer.
- With `--page none`, the default, the page keeps the size of the photo and its print resolution, if the photo has one.

## What it tells you

The result reports `line_width` in pixels and `ink`, the share of the page covered by lines. A warning comes with it when:

- more than 30% of the page is ink, which leaves little to colour. Try `--detail low` or `--lines thin`.
- very few lines were found. Try `--detail high`.
- the photo is smaller than 300 pixels, so the outlines are rough.

A picture with nothing to outline, such as one flat colour or a fully transparent file, stops with an error that says so, instead of giving an empty page.

## Photos from phones and cutouts

A phone photo stored sideways is drawn the way it is shown. In a picture with transparent parts, such as a cutout, those parts become white paper, and the cutout keeps its outline even where it is white itself.

## How it differs from nearby tools

- `image.filter.edge-detect` returns the raw edges of every change in brightness, white on black, with breaks, specks and texture. This page cleans them up, joins them, finds colour edges too, and draws them as even black lines to print.
- `image.convert.paint-by-numbers` divides the picture into numbered areas of flat colour with a key of paints. This page has no numbers or colours: you choose them.
