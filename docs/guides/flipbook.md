# Print a video as a flipbook

```sh
bin/cw run video.print.flipbook jump.mp4 -o flipbook.pdf
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

This takes ten pictures a second from the first 12 seconds. Two to six seconds
with one clear movement work best, so trim the video first.

For more control, take the pictures and lay them out in two steps:

```sh
bin/cw run video.frames.extract jump.mp4 --fps 12 --format jpg --max_frames 60 -o frames.zip
bin/cw run document.generate.flipbook frames.zip --leaf_width 80 --title "The jump" -o flipbook.pdf
```

1. Print on one side at 100%, without "fit to page". Paper of 160 g/m² or more
   flips best.
2. Keep the sheets in order, the first on top, and cut along the lines. You can
   cut several sheets at once.
3. Lay the piles on each other: the first row from left to right, then the next
   row. The small numbers then run from 1 to the end.
4. Knock the right edge on the table until it is even. Put two staples or a
   strong clip on the empty strip on the left.

If you cut each sheet alone, `--order rows` puts the leaves in reading order.
All pictures take the shape of the first one.
