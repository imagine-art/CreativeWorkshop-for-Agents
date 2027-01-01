# Find out what a font update changes

A new version of the brand font arrives. Will the brochure still break its lines
in the same places?

```sh
bin/cw run font.inspect.compare Brand-1.ttf --other Brand-2.ttf -o changes.json
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

Start with `advice` at the top. It says in plain words what the change means for
your text. `same_layout` is true when nothing will move and false when something
will. It is `null` when rules differ whose result was not checked, such as
ligatures; `not_checked` names them. Below that are the details:

| Entry | What it lists |
| --- | --- |
| `removed`, `added` | Characters that one of the two fonts does not have |
| `new_width` | Characters that take more or less room, which moves line breaks |
| `new_kerning` | Pairs of characters that stand closer or farther apart |
| `redrawn` | Characters whose shape changed |
| `line_height` | Heights that decide the distance between lines |
| `features` | Kerning, ligatures, small capitals and others that came or went |
| `facts` | Name, version, licence, weight and the axes of a variable font |

- Sizes are shares of the type size: a width of 0.6 is 6 points in 10 point type.
  So fonts with 1000 and with 2048 units can be compared.
- Lists stop after 200 rows. The counts are always complete.
- A desktop font and its web version should show no differences but a few
  removed characters. This finds a web font that was cut too far.
- For a variable font, the shapes of its default style are compared. Compare
  fixed styles with `font.instance.static` to look at the others.
- Kerning is compared pair by pair, for the first 1200 characters that both
  fonts have. Rules that a program applies only on request, such as small
  capitals, do not count as a change of the layout.
