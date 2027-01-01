# Find out which font is in a picture

```sh
bin/cw run image.analyze.font-identify poster.png -o fonts.json
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

The answer names the likeliest fonts of Google Fonts, all open and free to use:

```json
{
  "fonts": [
    { "font": "Bangers", "kind": "display", "score": 0.86, "link": "https://fonts.google.com/specimen/Bangers" },
    ...
  ]
}
```

The first run downloads a model of about 64 MB. After that everything stays on your computer.

- **Score above 0.5:** nearly always the font, when it is one of Google's.
- **Below that:** still right most of the time. Look at the whole list: the right one is nearly always among the five.

The score cannot tell that a font is not one of Google's. You then get the nearest free alternatives, sometimes with a
high score, for example Anton for Impact.

| Setting | Default | What it changes |
| --- | --- | --- |
| `most` | 5 | How many fonts to name. |

## Get a good result

- Cut the picture to the lettering, and to one font. Otherwise the largest lettering counts.
- On a photo, leave out everything but the lettering. The picture is then read as it is, and a warning says so.
- One clear word is enough, but one or two letters are not. More words make the answer surer.
- Large, level letters in one colour do best. Letters with an outline or a shadow, sideways ones and
  ones below 20 pixels are often read wrong.

## What it cannot do

- It knows Latin letters only.
- It names the family, such as Lato, and not the weight, such as Lato Bold.
- It does not know fonts that came out after early 2024, or fonts you have to buy.
- Some families share their Latin letters, for example Roboto and Heebo. No picture tells them apart, so they are
  named together, with the others under `same_letters`.
