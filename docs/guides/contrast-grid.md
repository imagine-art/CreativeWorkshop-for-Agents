# See which brand colours work together

```sh
bin/cw run color.accessibility.contrast-grid brand.palette -o contrast/
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

The folder holds a table and the same as data. In the table, each column is a
background and each row a text colour. Every tile shows a sample, the contrast
and what the pair is good for:

| Mark | Contrast | Good for |
| --- | --- | --- |
| `AAA` | 7:1 and more | All text, also for people with weak eyesight |
| `AA` | 4.5:1 and more | Ordinary text. Accessibility laws usually ask for this one. |
| `large` | 3:1 and more | Headings from 24 px, icons, borders of buttons and fields |
| `no` | less than 3:1 | Decoration only |

The table is an SVG, so it can go into a brand guide as it is. The data also
names the best text colour for each background, for a theme or a button style.

The input is a palette from `image.analyze.palette`, a GIMP palette, or a file
like this:

```json
{"colors": [{"hex": "#0b3954", "name": "Navy"}, "#ff6663"]}
```

A contrast is cut, never rounded up: 4.499 is shown as 4.49 and does not pass. A
see-through colour is judged as it looks on white.

When a colour you need fails, `color.accessibility.fix-contrast` changes it just
enough.
