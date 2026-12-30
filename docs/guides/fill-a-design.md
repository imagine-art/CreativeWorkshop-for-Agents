# Fill a design from a list

`design.template.render` takes one design and a list, and makes a finished badge, certificate, place card or social post for every row. Try it from the repository root.

```sh
bin/cw run design.template.render docs/guides/fill-a-design/badge.svg \
  --list docs/guides/fill-a-design/guests.csv --photos docs/guides/fill-a-design/photos.zip -o badges.zip
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

![Three badges made from one design](fill-a-design/output.png)

The ZIP holds a PNG for each row and `all.pdf` with one page for each, to print. With `--format pdf` the single files are PDFs too.

## The design

Draw it in Figma, Illustrator, Inkscape or any other program that saves SVG.

- **Words.** Write a heading of your list in braces, such as `{name}`, wherever its value belongs. `{row}` is the number of the row. Export the text as text and not as outlines.
- **Photos.** Draw a circle, an ellipse or a rectangle and name its layer `{photo}`, again with a heading of your list. In Figma, turn on "Include id attribute" when you export. The photo fills the shape and is cut to its outline, and a line around the shape stays. In a row without a photo you see the shape as you drew it.
- **Colours and sizes.** If you edit the SVG by hand, braces work in its attributes as well, such as `fill="{colour}"`.

Words that would run over the edge of the page are made smaller until they fit. If there is something beside the text, draw a rectangle around the space it may take and name it `{name} box`. It can be invisible. `--fit-text false` turns this off. Text does not go on in a second line, so leave enough room for long names.

## The list

A CSV as any spreadsheet saves it, with headings in the first row. It can have 500 rows, which takes about a minute. For photos, write the file name with or without its folder and ending. JPEG, PNG, WebP, AVIF, TIFF, BMP and GIF work, and photos that were taken sideways are turned.

The files are named after the first column. `--name "{class}-{name}"` puts names together from others.

## Size and fonts

A PNG has the size of the design. `--width 2000` makes it larger, which is good for printing or for sharp screens. A page of `all.pdf` has the real size: a design of 90 mm is 90 mm wide on paper.

The fonts of the design have to be installed on this computer. If one is not, another one is used, and the result says which. Letters that a font does not have, such as Arabic or Chinese ones, are taken from another installed font.

## Good to know

- Look at a few pictures before you print hundreds, above all the longest names.
- Pictures in the design have to be inside the SVG file or lie next to it.
- Words behind a value in the same line do not always move along when the value is long. Put them into a text of their own, or above and below it.
- CSS variables and text that flows in a box or along a curve are not filled reliably. Use plain text lines.
- To fill the fields of a PDF form instead, use `document.pdf.mail-merge`.
