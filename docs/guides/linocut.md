# Linocut and woodcut block prints

`image.convert.linocut` turns a photo into a block print. Dark parts stay as bold flat ink, the mid tones
are carved as tapered gouge strokes that follow the shapes of the picture, such as fur, folds and faces, and
the light parts are cut away to bare paper, with short chisel marks left by the tool. The paper has a light
grain and the ink is picked up a little unevenly, as in a hand-pulled print.

```bash
cw run image.convert.linocut photo.jpg -o linocut
cw run image.convert.linocut photo.jpg --style woodcut -o woodcut
cw run image.convert.linocut photo.jpg --colors 3 -o reduction
cw run image.convert.linocut portrait.jpg --inks "#b8352a,#1b1a17" --paper "#f7f1e3" --density 0.7 -o portrait
```

The output folder holds three files:

- `<name>.image.png`: the finished print, the same size as the upright photo.
- `<name>.template.png`: a mirrored, carve-ready block template. It is mirrored because a block prints in
  reverse. Black is where the block stays raised and prints, white is where it is carved away. Trace it onto
  the block, or print it and transfer it.
- `<name>.layers.zip`: one PNG per ink colour, in printing order from the lightest ink, each showing where
  that ink is printed.

## Settings

| Setting | Default | Meaning |
|---|---|---|
| `style` | `linocut` | `linocut` cuts a smooth block. `woodcut` adds the grain of the wood plank as thin lines through the ink. |
| `inks` | `""` | One to three ink colours as hex, lightest first, separated by commas. Empty uses black, or a classic reduction palette for two or three colours. |
| `colors` | `1` | How many ink colours to print as reduction layers, when `inks` is empty. |
| `paper` | `#f2ead8` | Colour of the paper as hex. |
| `density` | `0.5` | How closely the carved gouge lines are spaced: `0` is sparse and bold, `1` is fine and dense. |
| `detail` | `0.5` | How much small detail is kept: `0` simplifies the shapes and tones, `1` keeps fine features. |
| `texture` | `0.6` | Paper grain and uneven ink pickup: `0` is perfectly flat, `1` is rough and hand-printed. |

## Reduction prints

With two or three inks the print is built like a reduction print. The lightest ink is printed first over
everything that is not bare paper, then each darker ink is printed over the darker tones. The carved gouge
strokes and the cut-away areas show the paper through every layer.

## Choosing another art effect

- `image.convert.coloring-page` makes black outlines on white paper for colouring by hand.
- `image.convert.screen-print` separates a picture into screen printing films, one per ink.
- `image.adjust.posterize` reduces the tones of each colour channel without carving strokes.
- `image.effect.vintage-print` gives a photo the look of an old black and white print.

## Limits

Pictures longer than 1300 pixels are analysed on a reduced copy, and the strokes are then drawn at the
original size. Fully transparent parts of a cut-out are treated as carved away and show the paper. Translucent parts remain
in the print as lighter ink, and the carving template keeps their shapes. A picture of one
flat tone becomes solid ink or bare paper, depending on its lightness, and returns a warning. The result is an
8-bit PNG. Colour profiles and print resolution are kept.
