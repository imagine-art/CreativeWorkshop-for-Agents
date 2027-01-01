# Convert a DXF drawing to an SVG

Turn a CAD, CNC, or laser-cutter DXF file into a clean, layered SVG at its
real-world size so you can preview it in a browser or edit it in a design app.

```sh
bin/cw run drawing.convert.svg bracket.dxf -o bracket.svg
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

- **Layers stay organized.** Each DXF layer becomes its own named `<g>` group
  in the SVG. Pass `--layers single` if you want all geometry flattened into
  one group.
- **Real-world size is preserved.** The drawing's `$INSUNITS` header is
  converted to millimetres by default (`--units mm`, `inch`, or `px`). If a
  DXF file has no unit set, `--default-units` chooses how to read its numbers.
- **Hidden layers stay out by default.** Layers turned off or frozen in CAD are
  skipped unless you pass `--include-hidden true`.
- **CAD colors adapt to the canvas.** AutoCAD's adaptive black/white color
  (index 7) draws as black on transparent or white backgrounds and white when
  `--background black` is selected.
- **Uniform line thickness for previews.** Pass `--uniform-stroke true
  --stroke-width 0.5` when a CAD file has thin or mixed lineweights and you
  want every cut line equally visible.
