# Check a picture for color blindness

About 1 in 12 men and 1 in 200 women cannot tell some colours apart. This shows a
chart, map, design or photo the way they see it.

```sh
bin/cw run image.filter.simulate-cvd chart.png -o seen.png
bin/cw run image.filter.simulate-cvd chart.png --condition protan --amount 0.6 -o weaker.png
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

| `--condition` | How common | What looks alike |
| --- | --- | --- |
| `deutan` | The most common | Red and green, orange and light green, blue and purple |
| `protan` | Less common | Green and orange, red and brown, pink and blue. Red also looks dark, so red on black is hard to read. |
| `tritan` | Very rare | Blue and green, yellow and light pink |

Many people have a weaker form, which `--amount` shows. The default is the strongest
form: a design that works there works for the others too.

When two things look the same, do not leave it to colour alone. Add a label, a
symbol or a pattern, or make one of them much lighter than the other.

The result is what an average person sees on an ordinary screen. It is not a test of
anybody's eyes. To check a list of colours instead of a picture, use
`color.accessibility.simulate-cvd`.
