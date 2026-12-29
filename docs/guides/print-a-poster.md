# Print a poster on ordinary paper

```sh
bin/cw run document.pdf.poster flyer.pdf --columns 3 -o poster.pdf
bin/cw run document.pdf.poster flyer.pdf --width 1000 --paper a3 -o poster.pdf
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

`columns` is the easy way: three sheets next to each other, and the poster gets
as tall as it needs. `width` sets the finished width in millimetres. The result
tells the size and the number of sheets, so look at it before you print.

**Print at 100%**, without "fit to page". Then:

1. Lay the sheets out by their names: A1, B1, C1 is the first row, A2 begins the
   second.
2. Cut the right edge of a sheet at the marks, or keep it as the strip for the
   glue.
3. Lay the next sheet over the strip until the picture meets. The strip is
   `overlap` wide.

- For a photo, make a PDF of it first with `image.convert.pdf`.
- Text and drawings stay sharp at every size. A photo inside the PDF does not
  gain detail: a poster is looked at from far away, so about 100 pixels per inch
  are enough.
- A sewing pattern or a plan has to keep its real size. Give its own width as
  `width`; `enlarged_percent` in the result then says 100.
- Forms and comments are printed as they are seen.
