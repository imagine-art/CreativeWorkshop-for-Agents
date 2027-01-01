# Refine cutout edges and hair

`image.segment.matte` turns a rough cutout or subject mask into a detailed alpha
matte so hair, fur and soft edges stay natural, and removes background colour
fringes from semi-transparent border pixels.

```sh
bin/cw run image.segment.matte cutout.png -o refined.png
bin/cw run image.segment.matte portrait.jpg --mask rough-mask.png -o refined.png
bin/cw run image.segment.matte cutout.png --method detailed --edge_width 16 -o refined.png
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

Passing the original photo together with a rough mask (`--mask`) gives the
cleanest hair and edge detail, because both foreground and background colours
are still present around the border. You can also pass an RGBA cutout directly
without `--mask` to refine its existing transparency and clean up colour halos.

- `edge_width`: how many pixels around the rough edge are solved for fine
  detail. 10 works for most cutouts; increase to 16 to 30 for loose hair or
  fur, or lower to 3 to 6 for crisp product edges.
- `method`: `balanced` solves the alpha matte from local colour lines and suits
  most portraits and products. `detailed` uses a tighter colour-line solve for
  fine strands. `fast` aligns edges with a colour guided filter and runs much
  faster on very large photos.
- `defringe`: removes background colour spill from semi-transparent pixels so
  the cutout composites cleanly over dark or light backdrops. 0.85 is a safe
  default; set 0 to keep original pixel colours untouched.
- `tightness`: negative values pull the matte slightly inward to trim stubborn
  halos; positive values keep faint wispy strands.
- `feather`: adds an optional soft blur (in pixels) to the final alpha edge.

The output is an 8-bit transparent PNG with the size, colour profile and print
resolution of the input image. If `--mask` has a different size from the photo,
it is scaled to match. Passing an image with an alpha channel (such as an RGBA
cutout) as `--mask` always uses its alpha channel; passing a grayscale or RGB
mask without an alpha channel uses its brightness. Hidden colours stored under
fully transparent pixels of the input image are ignored so they cannot change
the visible result.

If the foreground and background have the exact same colour at the boundary, no
colour-based matte can separate them; use a tighter rough mask or adjust
`edge_width` and `tightness`. To create an initial cutout from a plain photo
first, run `image.background.remove` or `image.segment.subject`.
