# Lay parts out on sheets

`vector.layout.nest` takes the shapes of an SVG and lays them out on sheets so that little material is wasted. It turns the parts, fits them
into each other, makes copies and starts another sheet when one is full. Use it for laser cutters, vinyl, sticker sheets, paper and fabric.

```bash
bin/cw run vector.layout.nest parts.svg --copies 6 -o out/
bin/cw run vector.layout.nest parts.svg --sheet a4 --copies "4,star=12" --gap 3 -o stickers/
bin/cw run vector.layout.nest pattern.svg --width 1400 --height 900 --turning half --effort best -o fabric/
```

The folder gets two files: an SVG with all sheets below each other, and a ZIP with one SVG for each sheet. Both are in millimetres. For
a cutting program, turn a sheet into a DXF with `vector.convert.dxf`.

- **Parts:** shapes that touch, or lie inside of one another, are one part. A ring keeps its hole and a badge its logo. If a part has loose
  pieces, put them in a group and use `--parts groups`.
- **Size:** parts keep the size that is written in the SVG. A drawing without units counts 96 to the inch.
- **Copies:** a number for all, or `name=number` for single parts. Names are those of layers in Inkscape or the ids in the SVG. `star=0` leaves
  one out.
- **Turning:** `quarter` turns by 90 degrees. `half` keeps the grain of wood or fabric, `none` keeps parts upright and `free` takes steps of
  10 degrees. Parts are never mirrored.
- **Gap and margin:** the space between two parts and to the edge of the sheet. The finished sheets are measured again, and it stops rather
  than give you parts that are too close.
- **Left over:** `last_sheet_length_mm` in the result says how much of the last sheet is used, from the left. The rest is one piece that you can
  keep.
- **Background:** a rectangle as large as the page is left out, and the result says so.

## Limits

- It finds a good layout, not always the best one. `--effort best` looks longer.
- Nothing is laid inside the hole of another part.
- At most 1000 parts and 100 sheets. Text needs its font on this computer, or `vector.text.to-path` first.
