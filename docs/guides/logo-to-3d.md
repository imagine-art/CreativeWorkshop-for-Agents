# Turn a logo into a 3D model

`vector.convert.mesh` gives an SVG thickness. It works for logos, icons and lettering, and the result can be rendered or 3D printed. Try it from the repository root.

```sh
bin/cw run vector.convert.mesh conformance/fixtures/vector/mark.svg --depth 10 --step 2 -o logo.glb
bin/cw run 3d.render.still logo.glb -o logo.png
bin/cw run vector.convert.mesh conformance/fixtures/vector/mark.svg --size 60 --format 3mf -o badge.3mf
```

All sizes are in millimetres. The back of the model lies at zero and the picture faces up, so it goes on a printer's plate as it is. A GLB stands upright and faces the viewer. Colours go all the way through, so the back shows the picture mirrored unless there is a base.

- `layers`: `raised` lifts each shape by `step` above the shape it is drawn on. `flat` keeps every colour at one height. `outline` makes one solid from the outer shape and fills its holes.
- `format`: `glb` for rendering. `3mf` holds one named part per colour, so a slicer can give each its own filament. `stl` is one solid without colour.
- `base`: separate letters fall apart when printed. `contour` adds a plate that follows the artwork, `rectangle` a plain one. Set `base_margin`, `base_depth` and `base_color` to change it.
- `background`: use `remove` when a plain shape fills the whole picture behind the logo.

To film the logo turning once around, save this as `spinning-logo.yaml` and run it on an SVG.

```yaml
recipe: my.spinning-logo
summary: Film an SVG logo turning once around.
input: Vector
output: Video
steps:
  - vector.convert.mesh: { depth: 10, step: 2 }
  - 3d.render.turntable: {}
```

To let the logo burst, or form out of flying pieces, [shatter it](shatter-a-logo.md).

What a solid cannot show changes, and the run says so. A gradient becomes its average colour, a pattern becomes one colour, and shadows and blurs are left out. A shape that is less than half opaque tints what is under it, and disappears where nothing is under it.

A photo inside the SVG is left out. Trace it first with `image.vectorize.trace`. Lettering needs its font on this computer, otherwise the run stops: convert the text to outlines in the design app. Lines finer than about 1/5000 of the longest side are dropped.
