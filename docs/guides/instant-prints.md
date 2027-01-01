# Print instant-photo prints

Turn your photos into prints that look like instant film: a classic Polaroid
with a square picture, an Instax mini or an Instax Wide. Each print has the
real size of the film, a frame with the thick bottom edge, and optionally a
short handwritten caption. The prints are laid out at that size on A4 or US
Letter, with bleed and cut marks, so you can print the sheet and cut the
prints out.

Put the photos in a ZIP file. They are printed in the order of their names,
with numbers in counting order, so `2.jpg` comes before `10.jpg`.

**The command line and recipes need a ZIP file, even for one photo.** The
`photos` input is an Archive, so passing a single PNG or JPEG directly to
`bin/cw run`, or to this step in a recipe, stops with `wire.type-mismatch`.
Put that one photo in a ZIP:

```sh
python3 -m zipfile -c photos.zip photo.png
bin/cw run document.generate.instant-prints photos.zip -o prints/
```

Only the typst adapter, when it is called directly, also accepts a single
picture without a ZIP.

The folder gets two files: `photos.document.pdf`, the sheets to print, and
`photos.preview.png`, a picture of every sheet, one under the other.

Print the PDF at actual size (100 percent), not "fit to page", on photo paper
or card. Then cut along the cut marks in the margin: each mark lines up with
one edge of the prints.

![Four classic prints on A4 with captions](instant-prints/classic.png)

## Sizes

| `film` | Print | Picture | Side and top border | Bottom edge |
| --- | --- | --- | --- | --- |
| `classic` | 88 × 107 mm | 79 × 79 mm, square | 4.5 mm | 23.5 mm |
| `mini` | 54 × 86 mm | 46 × 62 mm, portrait | 4 mm | 20 mm |
| `wide` | 108 × 86 mm | 99 × 62 mm, landscape | 4.5 mm | 19.5 mm |

The outer sizes and picture sizes are the published ones: Polaroid 600, i-Type
and SX-70 film is 88 × 107 mm with a 79 × 79 mm picture, Instax mini film is
54 × 86 mm with a 46 × 62 mm picture, and Instax Wide film is 108 × 86 mm with
a 99 × 62 mm picture. The side borders are equal, and the top border is as
wide as a side border, so the rest of the height is the thick bottom edge
where the caption goes.

How many prints fit on one sheet:

| Film | A4 | Letter |
| --- | --- | --- |
| `classic` | 4 (2 × 2) | 4 (2 × 2) |
| `mini` | 9 (3 × 3) | 8 (4 × 2, sheet turned) |
| `wide` | 4 (2 × 2, sheet turned) | 4 (2 × 2, sheet turned) |

These counts are for the default bleed of 2 mm. US Letter is shorter than A4
(279.4 mm instead of 297 mm), so it holds eight mini prints: three rows of
mini prints with bleed and cut marks do not fit on it.

With `orientation auto`, the sheet is turned when more prints fit that way.
`portrait` or `landscape` keeps it as asked; for example `wide` on A4 in
portrait holds 3 prints. When there are more photos than fit on one sheet,
more sheets follow.

Between the bleed of neighbouring prints there is always 4 mm of empty paper.
The cut marks are in the margin outside the bleed, at least 4 mm from the edge
of the sheet.

## Captions

Write captions in `caption_text`, one for each photo in the same order,
separated by `|`:

```sh
bin/cw run document.generate.instant-prints photos.zip --caption_text "Summer with the cat.|Good boy!|Sunflowers, August|تولدت مبارک" -o prints/
```

Or give a text file with `--captions`, one caption per line. A CSV whose first
row has a `caption` column also works; add a `photo` column with the file
names to match captions to photos by name. An empty caption leaves the bottom
edge blank. `\n` inside a caption starts a new line.

Captions are printed as written, with their punctuation, and `#`, `@` and `*`
are not read as markup. A long caption is set smaller, and wraps onto more
lines, so that it fits the bottom edge. A caption that still does not fit at
6 points stops the run and names the photo. Captions use a handwritten style
(Caveat or Patrick Hand) when such a font is installed, and otherwise the
usual document font. Persian, Arabic and Hebrew captions are set from right
to left. A letter that no installed font has stops the run instead of
printing an empty box; give a font that has it with `--font`.

## Frames and film look

![Nine Instax mini prints on one A4 sheet with cream frames and the instant tone](instant-prints/mini.png)

![Instax Wide prints with black frames and the warm tone](instant-prints/wide.png)

`frame_color` is `white` by default, or `cream`, `black`, `kraft`, `pink`,
`blue`, `mint`, `yellow`, or any colour such as `#f6c6d3`. On a dark frame the
caption is printed light.

`tone` gives a subtle instant-film look: `instant` softens contrast and lifts
the blacks, `warm` adds a warm cast, and `mono` makes a grey print. `mono`
turns colours grey by their brightness (luma), so a blue sky stays darker
than white.

## Settings

| Setting | Default | What it changes |
| --- | --- | --- |
| `film` | `classic` | `classic`, `mini` or `wide`. |
| `paper` | `a4` | `a4` or `letter`. |
| `orientation` | `auto` | `auto`, `portrait` or `landscape`. |
| `frame_color` | `white` | Colour of the frame. |
| `tone` | `none` | `none`, `instant`, `warm` or `mono`. |
| `caption_text` | empty | Captions separated by `|`. |
| `bleed_mm` | `2` | How far the frame colour runs past each cut line, 0 to 5 mm, so a cut slightly off leaves no white edge. |
| `cut_marks` | `true` | Cut marks in the margin of the sheet. |

## Photos

- Each photo is cropped to the shape of the picture window, keeping the
  middle. Cropping that follows faces is not included.
- Photos are turned upright the way the camera saved them.
- See-through parts of a photo show the frame colour, and half see-through
  parts blend with it.
- 16-bit grey photos are scaled to the full range of greys, and grey and CMYK
  photos are converted to RGB.
- A photo below 150 dpi in its window still prints, and the warnings say how
  many pixels it needs to print sharp.
- A phone JPEG whose extra images are only previews (an MPO file) prints its
  main photo, and the warnings say so. An animation, a TIFF with several
  pages, or an MPO with a second full view, such as a stereo photo, is
  refused; save the picture you want as a PNG or JPEG first.

## Colours for printing

The intended print colour space is **sRGB**. Every photo is converted to sRGB
from its embedded colour profile, and a photo without a profile is treated as
sRGB. The photos in the PDF carry an sRGB profile, and the PNG preview does
too. Print the PDF as sRGB and let the printer convert it to its own colours.

## How it differs from nearby tools

- `image.composite.print-sheet` puts several copies of one photo on a sheet
  at a chosen size, such as passport photos. This tool frames each photo as
  an instant print, with its own caption.
- `image.photo.passport-sheet` prepares passport photos.
- `image.composite.border` adds a plain border around one picture, in pixels,
  without a sheet layout.
- `document.generate.photo-calendar` makes one page for each month.
- `document.generate.greeting-card` makes a folded card.
