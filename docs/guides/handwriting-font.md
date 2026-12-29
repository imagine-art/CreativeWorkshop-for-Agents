# Turn your handwriting into a font

Print a sheet, write one character in each box, take a photo and get a font you can type with.

## 1. Print the sheet

Put the name of your font in a text file. It is printed on the sheet and becomes the name of the font.

```sh
echo "Anna's Hand" > name.txt
bin/cw run font.generate.handwriting-sheet name.txt --paper us-letter -o sheet.pdf
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`. Leave out `--paper` for A4.

`--pages 2` or `--pages 3` lets you write everything more than once. Repeated letters in a word then look
different, as they do in real writing.

## 2. Fill it in

- Use a dark pen, such as a black or blue ballpoint or a fine marker.
- Letters stand on the solid line. A small x reaches up to the dotted one.
- Boxes that say `only mark` take the accent alone. For é, write only the stroke.
- Leave out what you do not need. Those characters are missing from the font, and the report names them.

## 3. Take a photo and make the font

Scan the sheet, or lay it flat and photograph it from above. All eight black squares should be in view and in
focus. Tilt, shadows and warm light are evened out.

```sh
bin/cw run font.generate.handwriting photo.jpg -o my-font/
bin/cw run font.generate.handwriting page1.jpg --extra-images "page2.jpg,page3.jpg" -o my-font/
```

The folder gets the font and a report in JSON. Look at these entries in the report:

| Entry | What it tells you |
| --- | --- |
| `missing` | Boxes without writing |
| `missing_accents` | Accents without writing; é stands for the acute, and so on |
| `touching` | Letters that ran far into the next box and were cut at the printed line |
| `added` | Characters made from yours: accented letters, curly quotes, dashes, ¿ and ¡ |

If the scan is a PDF, turn it into pictures with `document.render.pages` first.

## Settings

| Setting | What it does |
| --- | --- |
| `--name` | Another name than the printed one |
| `--format woff2` | A font for a website |
| `--spacing 1.3` | More space between letters |
| `--straighten 1` | Puts every letter exactly on the line; 0 keeps your own ups and downs |
| `--thicken 15` | Makes a thin pen bolder |

## Good to know

- Letters do not join up. For joined writing, end each letter with a short stroke.
- The sheet has the Latin alphabet, digits and signs. With the accents it covers most European languages that use it.
- Repeated letters change by themselves in browsers. In Word, turn on contextual alternates in the font settings.
- To add another alphabet from a font you have, use `font.merge.combine`.
