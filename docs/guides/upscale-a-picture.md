# Upscale a picture

When a photo, logo or generated picture is too small for a print, a banner or a 4K screen, make it bigger
with an AI model instead of an ordinary resize, which only spreads the same pixels out and looks soft.

```sh
bin/cw run image.enhance.upscale photo.jpg -o photo-big.jpg
bin/cw run image.enhance.upscale logo.png --scale 2 -o logo-2x.png
```

On Windows use `bin\cw.cmd`. `--scale` is 2, 3 or 4 (the default): how many times wider and taller the
result is. The model, Real-ESRGAN x4plus, always works at 4x; for 2x and 3x the result is then resized down,
as Real-ESRGAN's own tools do.

The result keeps what the picture was: a JPEG stays a JPEG, a PNG stays a PNG, transparency stays
transparent, gray stays gray, and a 16-bit gray PNG or TIFF stays 16-bit. Its colour profile is kept, and a
photo stored sideways with a camera orientation tag comes out upright.

It runs offline on the CPU. The first use downloads about 650 MB: the CPU build of PyTorch, the 67 MB
upscaling model, and the two models that [clean up noise and JPEG blocks](clean-noise-and-jpeg-blocks.md).
On four CPU threads a 480x320 picture takes about 40 seconds to become 1920x1280, and time grows
with the number of pixels. The model processes overlapping tiles and resizes each tile before assembly.
Memory use still grows with the output size. The same picture always gives the same file.

What it adds is the model's best guess at detail, not information the picture never had: it makes edges,
text and textures crisp, but it can't recover a face or a number plate that was a blur. Results of more than
16384 pixels a side or 64 megapixels are refused with a message; use a smaller scale or crop the picture
first with `image.geometry.crop`. Animations are refused too; take the frames out with
`image.animated.extract-frames` and upscale those.
