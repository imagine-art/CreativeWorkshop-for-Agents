# Make brand colours readable

Many brand colours are too pale for text on white. This makes each colour just
dark or light enough, and keeps its hue, so the palette still looks like yours.

```sh
bin/cw run color.accessibility.fix-contrast brand.palette -o readable/
bin/cw run color.accessibility.fix-contrast brand.palette --background "#101820" --level strict -o dark-mode/
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

The folder holds the new palette and a report with every colour before and
after. The input is a palette from `image.analyze.palette`, a GIMP palette, or
a file like this:

```json
{"colors": [{"hex": "#ff6600", "name": "Orange"}, "#ffd400"]}
```

| Level | Contrast | Use it for |
| --- | --- | --- |
| `large-text` | 3:1 | Headings from 24 px, icons, borders of buttons and fields |
| `text` | 4.5:1 | Ordinary text (WCAG AA) |
| `strict` | 7:1 | Higher contrast for ordinary text (WCAG AAA) |

Colours that already pass stay exactly as they are. A see-through colour is
judged as it looks on the background, and becomes solid when it has to change.
The report shows the blend as a hex preview. Its contrast is measured before
rounding that preview, so a small change in opacity can matter even when the
two hex previews look identical.

On a middle gray, not even black or white may reach the level. The run then says
how much contrast is possible, so that you can choose another background.
