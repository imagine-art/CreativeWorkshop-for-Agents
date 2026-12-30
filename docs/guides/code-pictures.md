# Make a picture of source code

`design.typeset.code` draws code with coloured syntax in an editor window, for slides, posts, tutorials and videos.

```bash
bin/cw run design.typeset.code app.py --title app.py -o app.svg
bin/cw run design.typeset.code app.py --lines 10-25 --highlight 12,18-20 --line_numbers true -o part.svg
bin/cw run design.typeset.code app.js --theme paper --backdrop transparent -o clear.svg
bin/cw run vector.render.raster app.svg -o app.png
```

- **Language:** the file extension and text guide detection. For a Makefile or Dockerfile, set `--language make` or `--language docker` explicitly.
- **Lines:** `lines` cuts out a part. The numbers stay those of the file, also for `highlight`.
- **Long lines:** `--wrap 80` continues them below, after a space if there is one near.
- **Themes:** `dark`, `light`, `night`, `warm`, `paper` and `contrast`, which uses bold and italic letters and no colours.
- **Backdrop:** one hex colour, two with a comma for a gradient (`"#0f6e84,#3b3f9c"`), or `transparent`. `--margin 0` leaves it out.

Latin, Greek and Cyrillic letters and many signs work at once. For others, such as Chinese or emoji, give a `--font` that has
them. The code itself keeps its usual font. When a letter is missing, it stops and names the line. Letters that run from right
to left, such as Urdu and Arabic, cannot be drawn yet.
