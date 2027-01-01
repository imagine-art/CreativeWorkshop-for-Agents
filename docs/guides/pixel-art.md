# Turn a picture into retro pixel art

`image.convert.pixel-art` reduces a photo or illustration onto a crisp pixel
grid, maps its colours to an adaptive or classic retro palette, and optionally
adds ordered crosshatch shading or a 1-pixel sprite outline.

```sh
bin/cw run image.convert.pixel-art photo.png -o pixel.png
bin/cw run image.convert.pixel-art portrait.jpg --palette gameboy --width 64 -o gameboy.png
bin/cw run image.convert.pixel-art sprite.png --palette pico8 --outline dark --keep_size false -o sprite-1x.png
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

- `pixel_size`: how wide each pixel block is in input pixels (used when `width`
  is `0`). Smaller numbers keep more detail; larger numbers look chunkier.
- `width`: set an exact pixel-art grid width (for example `32`, `64` or `128`)
  instead of dividing by `pixel_size`. Height scales proportionally.
- `palette`: `auto` picks the best `colors` (2 to 256) from the visible pixels.
  Built-in retro palettes include `gameboy`, `pico8`, `nes`, `c64`, `cga`,
  `sepia` and `grayscale`. Use `custom` with `custom_palette` for your own
  comma-separated hex colours.
- `dither`: `ordered` adds classic 4x4 crosshatch shading; `floyd-steinberg`
  smooths colour gradients; `none` keeps flat pixel clusters.
- `outline`: on transparent cutouts and sprites, `dark` adds a 1-pixel shaded
  outline around the shape and `black` adds a solid black outline.
- `keep_size`: `true` scales the pixel grid back up with crisp nearest-neighbour
  edges to match the original size; `false` writes the small native 1x grid for
  game engines or tile editors.

Transparency is converted to crisp on/off pixel-art alpha, and hidden colours
stored under fully transparent pixels are ignored so they never bleed into
visible edges.
