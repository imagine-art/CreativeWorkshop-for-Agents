# Turn a picture of a formula into LaTeX

```sh
bin/cw run document.ocr.formula homework.jpg -o homework.tex
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

This reads printed and handwritten formulas from a screenshot, a scan or a photo. The first run
downloads a model of about 320 MB. After that everything stays on your computer.

| Setting | Default | What it changes |
| --- | --- | --- |
| `around` | nothing | `dollars` writes `$...$`, for a formula in a sentence of LaTeX or Markdown. `display` writes `\[...\]`, for one on its own line. |

## Get a good result

- Cut the picture to one formula, or to a few lines that belong together. Words around it are read as
  part of the formula. Lines below each other stay separate lines.
- Letters should be at least 15 pixels high, or a dot over a letter can get lost.
- Leave a little empty paper around it. Keep the edge of the table out of the picture.
- Hold the camera straight above the paper. Dark screens, blackboards and soft shadows are fine.
- Use plain or ruled paper. The lines of squared paper are often read as a table.
- Always compare the result with the picture. Letters that look alike, such as p and ρ, get mixed up.
  Signs that were hard to read are named in a warning, but not every mistake is noticed.

To compare, draw the result again:

```sh
bin/cw run design.typeset.math homework.tex -o homework.svg
```
