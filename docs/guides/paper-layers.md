# Cut a picture as a stack of paper layers

```sh
bin/cw run image.convert.paper-layers portrait.jpg --layers 6 --width 200 -o portrait-layers/
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

You get a preview and a ZIP with one SVG file for each sheet, for a cutting
plotter, a laser cutter or a craft knife. Stacked with a little space between
them, the sheets make a picture with real depth. With a lamp behind the stack it
becomes a light box.

1. Cut every sheet. Red lines are cuts, blue lines are marks. Assign them by
   colour in your cutting program, and give the marks a pen or a light engraving.
   Sheet 1 is the front, the last one is plain and goes to the back.
2. Keep the loose pieces, such as the pupil of an eye. The blue outlines on the
   next sheet show where to glue them. There is always paper behind them.
3. Stack the sheets with foam tape or strips of cardboard between the frames.

- **Colours:** `sheets.json` lists a colour from the picture for every sheet, to
  choose paper by. For all white paper, set `colors white`; the shadows alone
  draw the picture.
- **Light box:** keep `front dark`. Dark parts then have more paper in the way
  of the lamp. `front light` turns the order around, for a picture that is lit
  from the front and whose subject is bright.
- **Cutting by hand:** raise `detail` to 3 or more and use 4 sheets.
- **Size:** the SVG files are in millimetres. `width` includes the frame.

A portrait or an animal with light from one side works well. Busy backgrounds
give many small pieces, so remove the background first.
