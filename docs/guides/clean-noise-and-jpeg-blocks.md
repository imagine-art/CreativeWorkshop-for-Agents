# Clean up JPEG blocks and noise

```sh
bin/cw run image.restore.compression-artifacts forwarded.jpg -o clean.jpg
bin/cw run image.restore.denoise night.jpg -o clean.jpg
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

## Blocks and halos

A photo that was saved very small, or passed on through several apps, shows square blocks in even areas and
halos around edges. `image.restore.compression-artifacts` finds out how hard the picture was compressed and
cleans it by that much. The result says what it found as `found_quality`, on the 0 to 100 scale of JPEG quality.

Is it still blocky? Then the picture was probably cropped or resized and saved again at a better quality, which
hides the first save. Choose how strongly to clean it yourself:

```sh
bin/cw run image.restore.compression-artifacts screenshot.png --strength strong -o clean.png
```

`strong` suits a picture that is plainly blocky, `medium` one with halos, `light` one that is almost fine. Too
strong a choice smooths away fine texture. Drawings and codes with large even areas can read as more compressed
than they are, so look at the result, or choose `light`.

## Noise and grain

`image.restore.denoise` is for photos taken in low light or at high ISO. If the result looks too smooth, keep
some of the grain with `--strength 0.7`. For a light touch without an AI model, use `image.filter.denoise`.

## Good to know

- The result keeps its file type, size, transparency, colour profile and gray or 16-bit gray. A photo stored
  sideways comes out upright.
- It runs offline on the CPU and takes about 20 seconds a megapixel on four threads. The first use downloads
  about 650 MB, shared with [upscaling](upscale-a-picture.md).
- To enlarge a blocky or noisy picture, clean it first. Upscaling sharpens the blocks and the grain too.
- Detail that compression or noise wiped out completely does not come back.
