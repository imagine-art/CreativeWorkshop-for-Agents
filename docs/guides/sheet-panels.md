# Extract panels from a sheet with uneven gutters

Use a sheet with aligned rows and columns, a solid or transparent border, and visible gaps. This example extracts six crops from the supplied two-row sheet:

```sh
bin/cw run image.segment.sheet-panels conformance/fixtures/image/sheet-panels.png -o panels.zip --rows 2 --columns 3
```

In the ZIP, `panel-01-01.png` is the upper-left panel. Its source rectangle is at x=7, y=6, width=38, height=36. The wider middle panel starts at x=54 and is 46 pixels wide. The manifest lists all six source rectangles in reading order. Enable `--order right-to-left` to number columns from the right. Omit the row and column counts for automatic detection.

The crops use source pixels without resizing. The detector requires a clear grid with a sufficiently uniform border and full-width and full-height gutters. If labels, overlapping panels, or uneven alignment interrupt those gutters, the detected grid can differ from the expected grid. Supply the expected counts to require an exact grid.
