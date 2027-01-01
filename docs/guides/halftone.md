# Give a photo printing dots

```sh
bin/cw run image.effects.halftone portrait.jpg -o newspaper.png
bin/cw run image.effects.halftone portrait.jpg --style color --size 12 -o comic.png
bin/cw run image.effects.halftone portrait.jpg --shape line --angle 20 --ink "#c8102e" --paper "#fff4e0" -o poster.png
bin/cw run image.effects.halftone logo.png --paper transparent -o shirt.png
bin/cw run image.effects.halftone portrait.jpg --invert true --ink white --paper "#101820" -o night.png
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

- `ink` prints one colour. `color` prints with the four inks of a press, each at
  its own angle, which gives the small rosettes of a real comic.
- `size` is the distance between dots in pixels. Small dots keep more detail,
  large ones look more like pop art. Without it, about 120 dots go across.
- Dark parts get large dots that grow together, bright parts get small ones. The
  picture is as bright as before when you look at it from far away.
- `paper transparent` leaves only the ink, for a shirt, a sticker or your own
  background. Use `invert` for light ink on dark cloth.
- Transparent parts of the picture stay transparent.

For a photo with little contrast, run `image.adjust.auto-enhance` first. To make
the dots into shapes for a cutter or a vector program, run `image.vectorize.trace`
on the result.
