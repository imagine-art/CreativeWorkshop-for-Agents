# Hide a 3D picture in a pattern

```sh
bin/cw run image.convert.hidden-picture logo.png -o hidden/
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

You get a colourful pattern and an answer picture. The pattern hides your logo,
word or shape. It stands out in 3D once your eyes find it, without glasses.

**How to see it:** relax your eyes as if you looked at something far behind the
picture. The two dots at the top become four, then three. When there are three,
move your eyes slowly down and wait. Holding the picture close to your nose
first, then moving it away, helps too.

- **What to hide:** a dark shape on a light background, or a logo with a
  see-through background. Large, simple shapes and thick letters work best.
- **Photos:** make a depth map first, then hide that:

  ```sh
  bin/cw run image.analyze.depth photo.jpg -o depth.png
  bin/cw run image.convert.hidden-picture depth.png --read_as depth -o hidden/
  ```

- **Size:** a strip of the pattern must not be wider than about 6 cm where you
  look at it, the distance between two eyes. On a large poster, use more
  `strips`.
- **Easier or harder:** a smaller `depth` is easier to see. If you cross your
  eyes instead of relaxing them, use `--look cross-eyed`; otherwise the picture
  is pushed in instead of standing out.
- **Your own pattern:** `--pattern leaves.jpg` repeats your picture. It should
  be busy everywhere. Plain areas hide nothing.

Save and send the result as a PNG. Making it smaller or saving it as a strongly
compressed JPEG blurs the fine dots that carry the depth. Some people cannot see
such pictures at all, so keep the answer at hand.
