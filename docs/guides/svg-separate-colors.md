# Split an SVG into one layer per ink colour

Screen printing, vinyl cutting, laser work and pen plotting all need the drawing colour by colour. `vector.svg.separate-colors` makes a ZIP with one SVG for every colour. All of them have the canvas of the original, so they line up when you lay them on top of each other.

```bash
bin/cw run vector.svg.separate-colors poster.svg --tolerance 3 -o inks.zip
```

The ZIP has:

| File | What it is |
| --- | --- |
| `color-e11d48.svg` | Everything painted in that colour. A shape with a red fill and a blue outline is in both files, each time with only its own part. |
| `gradients.svg` | Shapes painted with a gradient or a pattern, which is not one ink. |
| `images.svg` | Pictures inside the SVG. |
| `layered.svg` | All colours in one file, each on a layer with its name in Inkscape. |
| `colors.json` | The colours from bottom to top, how many shapes use each, and the share of the canvas where it lies on top. |

## Settings

| Setting | Default | What it does |
| --- | --- | --- |
| `tolerance` | `0` | Join colours that look alike. The number is a colour difference (CIEDE2000): about 1 is just visible, 3 to 5 joins shades that were meant to be the same. The group takes its most used colour. |
| `include_strokes` | `true` | Separate the colours of outlines too. Off leaves outlines out. |
| `layered_svg` | `true` | Add `layered.svg`. |
| `ignore_background` | `true` | Leave out a plain rectangle behind everything. Its colour is in `colors.json`. |
| `max_colors` | `32` | Stop when there are more colours, which usually means that the file is a traced photo. |

## Good to know

- Colours count wherever they are written: attributes, `style`, style sheets, groups, `currentColor`, variables and clones. Rules in `@media` are left out, and so are scripts and animation.
- A colour with an opacity belongs to the layer of the solid colour and keeps its opacity.
- Text stays text. Words in another colour are still in the file without paint, so that the rest keeps its place. Turn text into paths first if the other side does not have the font.
- Shapes are whole in their own layer, also where another colour covered them. Nothing is cut out or widened for the press, and in `layered.svg` a colour that is used both below and above another one lies on one level.
- The area share is measured on a grid of 240 cells, without text, pictures and clipping. Use it to compare inks, not to order them.
