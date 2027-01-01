# Take the printing dots out of a scan

A press prints a photo as rows of small dots of ink. A scan of a magazine, a book, a newspaper or a comic shows
them, and they turn into wavy bands (moire) as soon as the scan is made smaller, shown on a screen or printed
again. `image.restore.descreen` finds how far apart the dots are, mixes them into even tones, and leaves the rest
of the page alone.

```sh
bin/cw run image.restore.descreen magazine-page.png -o clean.png
bin/cw run image.restore.descreen old-poster.jpg --spacing 16 -o clean.png
bin/cw run image.restore.descreen comic.png --strength 1.3 -o clean.png
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

| Setting | Default | What it changes |
| --- | --- | --- |
| `spacing` | `0` | The distance from one dot to the next in pixels. `0` finds it. Give it when no dots are found. |
| `strength` | `1` | How far the dots are mixed. Raise it when a pattern still shows, lower it to keep finer detail. |
| `area` | `dots` | `dots` changes only the parts that were printed with dots. `all` changes the whole picture. |

The result reports what was found: `spacing` in pixels, the number of `inks`, the `angles` their rows are turned
by, and `changed`, the share of the picture that was printed with dots.

## What to expect

- **Plain text stays as it was scanned.** A column of text or a heading on plain paper has no dots, so not one of
  its pixels changes. A print is taken to be the patch of ink its dots lie in, and paper lies between that and
  the text.
- **Clear paper keeps a word apart from a print.** The dots of a print are never further apart than their
  spacing. So a word, a heading or a rule with more clear paper around it than about a dot spacing and a half is
  a thing of its own, and it is left exactly as it is unless it holds rows of dots itself. This also holds for
  large dots, which are as far apart as letters are wide. Text with less paper than that between it and a print,
  or with no clear paper around it because the page is stained or unevenly lit, can be smoothed along with the print when
  it lies closer than about eight dots to a colour picture, or about three to a one-ink picture.
- **A spacing that fits no dots changes nothing.** With `spacing` given and no dots that far apart, the printed
  parts cannot be told from the text, so the picture is kept and a note says which spacing is found without
  being told. `area all` smooths the whole picture for the spacing you give, text included.
- **Black lines and letters printed over dots stay black.** Dots are mixed with the dots beside them, not across
  an edge. A plain blur turns the lines of a comic thin and grey. Small print in a tinted box keeps its strokes
  even where they are thinner than the dots are apart: dots run in even rows and letters do not, and that is
  how the two are told apart.
- **Heavy black lettering set close together over a light tint can hide the dots.** Then none are found, or
  they are found and little changes, and a note says so. Give `spacing` and `area all` for such a scan:
  `bin/cw run image.restore.descreen box.png --spacing 4 --area all -o clean.png`.
- **The picture keeps its brightness.** Dots are mixed as light, the way the eye mixes them at reading distance.
  Mixing the numbers of the file instead, as a plain blur does, makes a print darker than it is.
- **Colour prints lose a little more detail than black ones.** Several inks, each at its own angle, form rosettes
  about two dots wide. A print holds nothing finer than that, so the mixing reaches that far.
- **A picture without dots comes back as it was**, with a note. Lines of text, fences, stripes, ruled paper and
  the blocks of a JPEG file repeat too, and are not taken for dots.
- Transparency, 16 bits and the colour profile stay. The result is a PNG.

## Getting a good scan

- Scan at 600 dpi or more. Dots closer than 2.5 pixels cannot be told apart. A magazine has about 150 rows of dots
  to the inch, so 300 dpi leaves 2 pixels for each.
- Make the picture smaller after this, not before. Resizing first is what makes the wavy bands.
- Dots more than 12 pixels apart, as in a very large scan or an old poster, are not looked for, because bricks,
  tiles and windows repeat at that size too. Measure from the middle of one dot to the middle of the next and
  give that as `spacing`. The same goes for a screen of lines. Rows more than about 40 pixels apart cannot be
  followed: for those the picture is kept with a note, and `area all` smooths all of it.
- Prints made without a regular screen, such as most inkjet prints, have grain and no rows. Use
  `image.filter.denoise` for those.

## Related

- Clean a whole scanned PDF with `document.scan.cleanup`.
- Level a crooked scan with `image.geometry.straighten`.
- To put dots into a picture, for the look of a comic or for screen printing, see `image.convert.screen-print`.
