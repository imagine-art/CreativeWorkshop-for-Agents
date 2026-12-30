# Draw math formulas

`design.typeset.math` turns formulas written in LaTeX into an SVG for slides, worksheets, posts and videos. You do not need a
LaTeX program.

Write one formula on each line of a text file, here `steps.tex`:

```latex
2x + 6 = 14
2x = 8
x = 4
```

```bash
bin/cw run design.typeset.math steps.tex -o steps.svg
bin/cw run design.typeset.math steps.tex --numbers true --color "#123a7a" --background "#ffffff" -o blue.svg
bin/cw run vector.render.raster steps.svg -o steps.png
```

- **Lining up:** when every line has a relation such as `=` or `\leq`, the lines are put below each other at that sign.
  A `&` marks another place. `--align center` and `--align left` turn this off.
- **Sentences:** put formulas between `$` signs, as in `The area is $\pi r^2$.` Write an amount as `\$5`.
- **Commands:** fractions, roots, sums, integrals, matrices, `cases`, `aligned`, accents, `\text`, `\mathbb`, `\boxed`, `\color` and more.
  Dollar signs or `\[ \]` around a formula, comments, and `equation` and `align` blocks from a paper can stay.
- **Mistakes:** a missing brace or an unknown command stops the drawing, and the message names the line. Your own `\newcommand`
  definitions and packages such as `mhchem` do not work.
- **Letters:** Latin, Greek and Cyrillic. Text in other alphabets cannot be drawn yet.

The formula is also the description of the picture, for people who use a screen reader.
