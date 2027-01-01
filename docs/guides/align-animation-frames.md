# Align animation frames on one canvas

Put character frames that were exported at different sizes, or drawn in
different places, onto one shared canvas so the character does not jump when
the frames play. Each frame's visible drawing is measured from its
transparency, and one anchor point of that drawing is moved to the same spot
on every frame. By default the anchor is the feet.

```sh
bin/cw run animation.frames.align frames.zip -o aligned/
bin/cw run animation.frames.align frames.zip --anchor center --padding 4 -o aligned/
bin/cw run animation.frames.align frames.zip --canvas-width 512 --canvas-height 512 -o aligned/
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

The input is a ZIP of pictures, usually transparent PNGs. Names are read in
numeric order, so `frame_2.png` comes before `frame_10.png`. The result is a
folder with two files: a ZIP of aligned PNG frames named `frame_0001.png`
onward, all the same size, and a JSON report. The ZIP also carries the same
report as `alignment.json`, and it can go straight into sprite packing or
animation assembly.

- **Anchor.** `feet` (default) lines up the bottom edge and the middle of the
  lowest part of the drawing, so an outstretched arm does not push the body
  sideways. `bottom-center`, `center`, `top-center`, the corners and side
  middles use the edges of the visible content. `centroid` balances the
  visible pixels by opacity. `custom` uses `--anchor-x` and `--anchor-y`,
  fractions from 0 to 1 across and down the visible content.
- **Canvas.** By default the canvas is just big enough for every aligned
  frame. `--canvas-width` and `--canvas-height` set a fixed size; the anchor
  then sits at the matching spot of that canvas, for example at the bottom
  middle for feet. If a drawing would be cut off, the run stops and says how
  large the canvas needs to be.
- **Padding and trim.** `--padding` keeps a transparent border around the
  content. `--trim true` drops each frame's own transparent border, which
  gives a tighter canvas when the source frames are much larger than the
  character.
- **Faint pixels.** `--alpha-threshold` ignores pixels that are almost
  transparent, such as faint noise left by background removal.
- **Empty frames.** A fully transparent frame is kept as an empty output frame
  and listed in the report. `--empty-frames error` stops instead.
- **Pixels stay exact.** Frames only move by whole pixels and are never
  resized, so soft edges keep their colors and transparency. Centers of
  drawings with odd and even widths can differ by half a pixel after rounding.

Limits: up to 2000 frames, and a shared canvas of at most 64 million pixels.
A ZIP entry that is itself an animation or a multi-page picture is refused,
because only its first frame would be used. Frames without transparency are
treated as visible everywhere, so their own edges become the content.
