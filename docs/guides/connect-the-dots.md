# Connect-the-dots puzzles

`image.convert.connect-the-dots` turns a shape into a numbered page to print, with its answer.

```bash
bin/cw run image.convert.connect-the-dots cat.png -o puzzle.zip --set dots=80
```

The bigger dot starts each shape; join the numbers in order and close back to the big dot.

## Settings worth knowing

- `dots`: 30 to 50 suits small children, 150 and up takes a while.
- `guide`: a faint copy of the picture behind the dots, for a first try.
- `holes`: turn off when small openings only add clutter.

## Limits

- It draws outlines only: detail inside a shape that has no opening is not dotted.
- Photos need a plain background; cut the subject out first with `image.background.remove`.
- Very crowded shapes can leave a few numbers close together; lower `dots`.
