# Print a video as a picture that moves under stripes

```sh
bin/cw run video.print.sliding-animation walk.mp4 -o walk.pdf
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

The PDF has two pages: a woven picture for paper, and black stripes for
transparent film. Slide the stripes over the picture and it moves. This is also
called scanimation or barrier-grid animation.

Only a sixth of the picture is seen at a time, so it looks dark. A dark figure on
a plain white background, seen from the side, works best. Trim the video to one
clear movement first; the recipe uses at most the first ten seconds and plays
the movement forwards and backwards.

For a movement that ends where it began, such as one full stride, and for a
preview, take the pictures and weave them in two steps:

```sh
bin/cw run video.frames.extract walk.mp4 --fps 12 --max_frames 60 -o frames.zip
bin/cw run document.generate.sliding-animation frames.zip --play loop -o walk/
```

The folder then holds the PDF and a GIF of what you will see.

1. Print page 1 on paper and page 2 on transparent film made for your printer.
   Use the same printer for both, at 100%, without "fit to page".
2. Lay the film on the paper, edge on edge. The first picture shows.
3. Hold the paper and slide the film slowly to the right. Keep the stripes
   upright; a slight tilt mixes the pictures.

If the picture is too dark, use fewer `--steps`. If neighbouring pictures show
through, use a wider `--stripe`, such as 0.8. All pictures take the shape of the
first one.
