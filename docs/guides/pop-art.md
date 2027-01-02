# Turn a photo into Warhol-style pop art

`image.convert.pop-art` turns a photo or portrait into Warhol-style pop art: the subject is separated from its background, flattened into bold silkscreen ink tones with optional dark ink outlines, and repeated across a 1×1, 2×2 or 3×3 grid where every panel gets its own contrasting colour scheme.

![Warhol 2x2 pop art example](pop-art/warhol-2x2.png)

Try it from the repository root:

```sh
bin/cw run image.convert.pop-art photo.jpg -o warhol.png
bin/cw run image.convert.pop-art photo.jpg --palette neon --grid 3x3 --gap 8 --gap_color black -o neon-3x3.png
bin/cw run image.convert.pop-art photo.jpg --palette retro --outlines bold --tones 3 -o retro-bold.png
bin/cw run image.convert.pop-art photo.jpg --palette pastel --grid 1x1 --gap 0 --outlines thin -o poster.png
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

## Grids, palettes and framing

![Neon 3x3 pop art example](pop-art/neon-3x3.png)

- **`--grid`**: `1x1` for a single poster, `2x2` (default) for the classic four-panel Warhol quad, or `3x3` for a nine-panel grid. Every panel uses a distinct subject-and-background colour combination.
- **`--palette`**:
  - `warhol` (default): hot pink, turquoise, sunshine yellow, tangerine and electric blue silkscreen pops.
  - `neon`: electric cyan, magenta, acid lime and deep midnight contrast.
  - `pastel`: soft mint, coral, lavender and butter yellow.
  - `retro`: mid-century mustard, teal, burnt orange and olive.
  - `monochrome`: high-contrast single-hue ink variations per panel.
- **`--gap` and `--gap_color`**: control the border and gutter between panels (`0` joins panels edge to edge; `white`, `black` or `auto` sets the border colour).

## Outlines, tones and vibrance

![Retro 2x2 with bold outlines](pop-art/retro-bold.png)

- **`--outlines`**: `none`, `thin`, `medium` (default) or `bold`. Draws crisp dark ink contours around the subject silhouette and major interior edges. All four levels stay visibly distinct even on small images such as 400×300.
- **`--tones`**: `2` to `5` flat ink levels inside the subject (default `4`). Lower values give stark graphic silhouettes; higher values preserve more shading planes.
- **`--vibrance`**: `0` to `1` (default `1.0`). Setting `0` produces neutral BT.709 luma-based greyscale across every palette.

## Print readiness and transparency

- Every output PNG embeds an **sRGB ICC colour profile** (converting inputs with an embedded RGB profile to sRGB first) and preserves the source print resolution, or defaults to **300 dpi** when none is present.
- Transparent cutouts have their empty background filled with each panel's bold background colour. Uniformly translucent artwork preserves its alpha channel so translucent designs remain visible.
- Multi-frame animations and multi-page TIFFs are rejected so frames are not silently dropped; phone JPEG/MPO files whose extra images are only previews are accepted using the primary frame.

## How this differs from related tools

- **`image.adjust.posterize`** only reduces bit depth per RGB channel on the original single image with its original colours; it does not separate subject from background, apply pop-art palettes, draw outlines or build a multi-panel grid.
- **`image.convert.cartoon`** keeps a photo's original scene colours in a single cel-shaded frame rather than remapping subject and background into contrasting multi-panel Warhol silkscreen palettes.
- **`image.convert.screen-print`** outputs a ZIP of black separation films and inks for physical screen-printing presses, whereas `image.convert.pop-art` produces a finished colour poster image.
- Unlike comic Ben-Day / halftone dot filters, `image.convert.pop-art` uses flat Warhol silkscreen colour planes without halftone dot patterns.

## What it reports

The output props report `width`, `height`, `grid`, `panels`, `panel_width`, `panel_height`, `palette`, `tones`, `outline_width`, `gap`, `subject_coverage`, `color_space` (`"sRGB"`), `dpi`, and `warnings` when an input is completely transparent or nearly flat.
