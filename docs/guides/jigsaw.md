# Jigsaw puzzles

`image.convert.jigsaw` turns a picture into a puzzle you can cut.

```bash
bin/cw run image.convert.jigsaw family.jpg -o puzzle.zip --set pieces=100 --set width=350
```

Print `print.png` at the width you chose, stick it on board, and cut along `cut.svg`.

## Settings worth knowing

- `pieces`: the grid is chosen so pieces stay near square, so the count is approximate; see `report.json`.
- `seed`: change it for a different cut of the same picture.
- `knob`: smaller tabs are sturdier in thin card.

## Limits

- Pieces are a jittered grid; there are no free-form or themed shapes.
- The cutting file has no kerf compensation.
- `print_dpi` under 150 in the report means the print will look soft.
