# Set the cut line and bleed for a print shop

Use `document.pdf.print-boxes` when the artwork already extends past the cut
line but the printer cannot find the finished size. For example, a 216 × 303 mm
sheet with 3 mm on every side finishes at 210 × 297 mm (A4).

```sh
bin/cw run document.pdf.print-boxes flyer.pdf -o print.pdf
bin/cw run document.pdf.preflight print.pdf --min_bleed_mm 3 -o check.json
```

For that sheet, look for `trim_size_mm` of `[210, 297]` and 3 on all four
edges of `bleed_mm` in the report. Check that the design actually extends
through the bleed. A box alone cannot fill a white border.

## Adjust individual edges

Measure inwards from the visible edges as the reader displays them, including
any existing crop and rotation. The four insets and the bleed default to 3 mm.
For a sheet with 5 mm of spare space on the left and 4 mm on the right,
keep 2 mm of bleed around the cut on odd pages only:

```sh
bin/cw run document.pdf.print-boxes book.pdf --pages odd --left_mm 5 --right_mm 4 --bleed_mm 2 -o odd.pdf
```

The operation replaces `TrimBox` and `BleedBox` on selected pages. Omit
`--pages` to update every page. A zero bleed makes the two boxes coincide.
The visible crop, sheet size and page content stay in place. Running it again
measures from the same edges, so the insets do not accumulate.

The run stops if an inset leaves too little space for bleed, the cut leaves
no area, or a selected page has an explicit `ArtBox` that could conflict with
the trim. Use an unsigned, unencrypted copy. This operation does not add
printer's marks or certify a PDF for a particular press.
