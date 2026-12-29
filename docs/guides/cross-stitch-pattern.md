# Make a cross-stitch pattern from a picture

```sh
bin/cw run image.convert.cross-stitch cat.png -o cat-pattern/
bin/cw run image.convert.cross-stitch logo.png --width_stitches 60 --colors 6 --leave_background true -o logo-pattern/
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

You get a preview and a PDF to print: the look when finished with its size, the
thread list, and the chart. Every thread has a sign, heavy lines mark ten
stitches, and red arrows show the middle, where stitching usually begins.

- **Size:** `width_stitches` sets the detail. With 14 count fabric, 80 stitches
  are 14.5 cm wide. A finer fabric, such as 18, makes the same pattern smaller.
- **Colours:** fewer colours are easier to stitch. Shades that look alike in
  thread are joined, so you can get fewer than you asked for.
- **Background:** see-through parts stay empty. For a logo on plain white, use
  `leave_background`.
- **Single stitches:** `tidy` gives a lone stitch the colour around it. Turn it
  off if small eyes or stars disappear.

A simple picture works better than a busy photo. Crop to the subject first.

The list names colours by hex value, not by the number of a thread brand. Hold
the printed list or the screen next to the threads in the shop. The amount of
thread is an estimate for full crosses with a fifth added for the ends.
