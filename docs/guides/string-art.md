# String art

`image.convert.string-art` works out how to draw a picture with one thread and a ring of nails.

```bash
bin/cw run image.convert.string-art face.jpg -o string-art.zip --set nails=240
```

Print `template.svg` at actual size, hammer a nail at each dot, tie the thread to nail 0 (the top) and follow
`steps.txt`, wrapping once around each nail on the way.

## Settings worth knowing

- `strength`: match it to the thread; thicker thread darkens more.
- `lines`: an upper limit. The winding stops by itself when more thread would not help.

## Limits

- One dark thread on a light round board; no colour.
- Faces and bold shapes read well; fine detail and text do not.
- `preview.png` is a simulation; real thread, board and nail size change the look.
