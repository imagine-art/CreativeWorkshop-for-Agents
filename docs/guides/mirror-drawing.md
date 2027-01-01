# Hide a picture in a mirror drawing

```sh
bin/cw run image.convert.mirror-drawing cat.jpg --mirror_diameter 66 -o cat-mirror/
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

You get a PDF to print and a preview. On paper the picture is bent beyond
recognition. Stand a shiny cup, can or tube on the circle, and it looks right
again in the mirror. Artists have hidden pictures this way for centuries.

1. Find a mirror: a polished steel cup, a chrome tube, or a can wrapped smoothly
   in mirror foil. It has to be round and stand straight, without getting
   narrower. Measure how wide it is and give that as `mirror_diameter`.
2. Print the PDF at 100 percent, not "fit to page". The circle must be as wide
   as your mirror.
3. Stand the mirror on the circle and look from the front, across the drawing.
   The words in the circle face you.

- **Where to look from:** the picture is exact for an eye 40 cm in front of the
  mirror and 40 cm above the table. Change `eye_distance` and `eye_height` if
  you will sit or stand elsewhere. A little to the side still works.
- **Height of the mirror:** the circle says how tall it must be.
- **Too large for the page:** a wide mirror needs larger paper, such as
  `--paper a3`. The picture is made smaller to fit, and you are told when it
  would get too small.
- **Pictures:** a face, an animal or a logo works best. Small lettering suffers,
  because no home-made mirror is perfect. A see-through logo gets white
  behind it, or the colour in `background`.
