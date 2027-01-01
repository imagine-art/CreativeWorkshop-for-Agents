# Send a drawing to a plotter or a laser

`vector.convert.gcode` turns an SVG into G-code, the language of most pen plotters, small laser cutters and CNC machines with GRBL. The
drawing keeps its real size, and 0, 0 is its lower left corner.

```bash
bin/cw run vector.convert.gcode drawing.svg --width 200 -o drawing.gcode
bin/cw run vector.convert.gcode logo.svg --fill cross --spacing 0.6 --pen-up "M3 S30; G4 P0.2" --pen-down "M3 S70; G4 P0.2" -o logo.gcode
bin/cw run vector.convert.gcode box.svg --machine laser --power "15,#ff0000=85" --speed "3000,#ff0000=300" --bed-width 400 --bed-height 300 -o box.gcode
```

- **Lines:** a line is followed along its middle, whatever its width. A filled shape is followed along its edge, and `--fill` adds parallel lines
  inside of it.
- **What is covered:** lines under a filled shape are left out, as in the picture. `--hide-covered false` draws them.
- **White** is the paper: a white shape on a coloured one cuts a hole, and is not drawn beside it. White lines are left out,
  and the result counts them. A dark shape with a white outline is followed where its dark part ends.
- **Colours:** each colour is one step. `--colors "#000000,#ff0000"` takes only these, in this order. A gradient counts as its average colour.
- **Text** is drawn as the outline of its letters.

## Pen plotters

The defaults lift the pen with a Z axis, 5 mm up. Many plotters have a servo instead, which the example with `M3` moves. The numbers after `S`
depend on your machine: try them with the pen a little above the paper. At each new colour the machine goes to 0, 0 and waits (`M0`), so that you
can change the pen.

## Lasers

- The weakest colour comes first, so that engraving is done before parts are cut out. Holes are cut before the edge around them.
- `--power` is in percent of `--full-power`, the largest `S` value of your machine. GRBL shows it as `$30`: 1000 is usual, and 255 on older ones.
- The laser is set to 0 on each way between two lines, and off at the end. It uses `M4`, so turn on laser mode in GRBL with `$32=1`.
- Lines are cut in the middle, without room for the width of the beam. `vector.convert.dxf` with `--kerf` makes room for it.

A laser can start a fire and hurt eyes. Look at the file in your laser program first, run it once with `--power 0`, and stay with the machine.

## Limits

- The result has straight pieces only, at most 0.03 mm away from the curve.
- `minutes_at_least` in the result does not count speeding up, slowing down and lifting the pen.
- Pictures inside the SVG are left out. Trace them first with `image.vectorize.trace`.
