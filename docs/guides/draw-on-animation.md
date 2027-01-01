# Make a drawing draw itself

`animation.generate.draw-on` turns an SVG into an animation in which a pen follows every line and the colours then fade in. Use it for a logo reveal, a signature, handwriting or a whiteboard video.

```sh
bin/cw run video.generate.whiteboard logo.svg -o logo.mp4
bin/cw run animation.generate.draw-on logo.svg -o logo.json
bin/cw run animation.generate.draw-on signature.svg --duration 2 --hold 0 -o signature.json
bin/cw run animation.generate.draw-on sketch.svg --line-color "#222222" --line-width 5 -o sketch.json
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

The first one is a video on a white background. The others are Lottie files with a see-through background, which websites, apps and After Effects can play at any size.

- `duration`: seconds until the drawing is finished. `hold` shows it a little longer.
- `overlap`: 0 draws one line after another, 1 draws all of them at the same time.
- `line_color` and `line_width`: the pen for shapes that have a colour but no outline. Lines of the drawing keep their own.
- `size`: the longest side in pixels.

**Order.** The lines appear in the order of the file, from back to front. Change the order of the layers in your design app to change it.

**Signatures and handwriting.** Draw them as open lines with a width. Lettering from a font and most traced pictures are filled shapes, so the pen goes around each letter.

**Photos, patterns, shadows and blurs.** No line can draw these. They fade in as a picture, and are not sharper than `size`.

**From a picture.** Turn it into an SVG with `image.vectorize.trace` first. A drawing can have up to 20,000 lines.
