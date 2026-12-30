# Make a photo mosaic

`image.composite.photo-mosaic` builds one large picture out of many small photos, such as a portrait made from a family album. Try it from the repository root.

```sh
bin/cw run image.composite.photo-mosaic portrait.jpg --photos album.zip -o mosaic.jpg
bin/cw run image.composite.photo-mosaic portrait.jpg --photos album.zip --photos-across 100 --size 12000 -o poster.jpg
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

## The photos

Put them into one ZIP; folders inside are fine. 100 photos or more, with bright, dark and colourful ones among them, give the best result. A ZIP can hold up to 2,000 files and 2 GiB, so shrink very large photos first. JPEG, PNG, WebP, TIFF, BMP and AVIF can be read. HEIC photos from an iPhone have to be saved as JPEG first. Animations, damaged files and photos above 50 megapixels are left out, and the result says how many.

Each place gets the photo that looks most like it. A photo that has been used often has to fit better to be chosen again, and the same photo, or a copy of it, comes back after four other places at the earliest. `--apart` changes that number. This needs enough different photos: 25 for the default of 4, and 100 for `--apart 9`, which is the number plus one, times itself. With fewer they come closer, and `photos_too_close` in the result says for how many places.

## The large picture

Choose one with a clear subject and strong contrast. A face should fill most of it. Parts that are see-through stay empty, so a cut-out gives a mosaic in the shape of a heart or a person. Add `--format png` to keep them see-through; a JPEG has white there.

- `--photos-across` is the number of photos along the longer side. With more, the picture is clearer. With fewer, you can see each photo better.
- `--tint` is how far the photos take on the colours of the picture. Try 0.5 if the picture is hard to recognise, and 0 to leave the photos as they are.
- `--photo-shape` cuts the photos to `square`, `landscape` (3:2) or `portrait` (2:3), always around their middle.

## Printing

`--size` is the longer side in pixels. At 200 pixels per inch, the default of 6,000 is enough for a print 76 cm (30 inches) long. For a poster of 120 cm use 9,600. The result can be a little smaller or larger, because every photo gets whole pixels: at most half a pixel for each photo along the side. It can have 300 megapixels, which is a square of 17,300 pixels. A narrow strip at the edges of the large picture is cut off if it does not fill a whole photo.
