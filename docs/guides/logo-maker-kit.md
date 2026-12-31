# Put a logo on real products

To cut, sew and 3D print the same logo, make all the files in one go:

```sh
bin/cw run vector.craft.maker-kit logo.svg -o out/
```

On Windows use `bin\cw.cmd`. The folder holds:

- `logo.cut-file.dxf` for a laser cutter, vinyl cutter or CNC router, with one layer per colour.
- `logo.embroidery.zip` with DST, PES, JEF, EXP and VP3 files, a stitch preview and a thread list.
- `logo.print-model.3mf` for a 3D printer, in the colours of the logo, on a base that holds separate letters together.

## Check before you make it

- Open `preview.svg` from the ZIP. Thin lines and small letters are the first to suffer in thread.
- Look at the lettering in all three files. If the SVG still holds live text, it needs the same font on your computer.
- Test a new material or fabric on a scrap first. The cut file does not allow for the width of the beam or blade.

## Sizes

- The cut file and the embroidery are 80 mm wide. The 3D model is 80 mm on its longest side, and its base adds 4 mm all around. A tall logo is therefore smaller in 3D.
- A coloured background rectangle can become a plate in the cut file. On a multicolour design, pure white counts as empty space when cutting. Embroidery and 3D can also omit a background rectangle, which makes the artwork larger. Remove it from the SVG first if all three should match.

For another size, a wider beam or a single machine format, copy
[the recipe](../../recipes/vector/craft/maker-kit.yaml), change its settings and run your copy, or use one step on its
own: [cutting](svg-for-cutting.md), [embroidery](svg-for-embroidery.md) or [3D](logo-to-3d.md).
