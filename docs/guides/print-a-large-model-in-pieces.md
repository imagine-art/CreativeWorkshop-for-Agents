# Print a large 3D model in pieces

`3d.print.split-to-fit` cuts a model that is too large for your printer into pieces that fit, and makes pegs to join them.

```sh
bin/cw run 3d.print.split-to-fit helmet.stl -o pieces.zip
bin/cw run 3d.print.split-to-fit statue.glb --height 600 -o pieces.zip
bin/cw run 3d.print.split-to-fit prop.stl --bed_width 250 --bed_depth 250 --bed_height 250 -o pieces.zip
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

The ZIP has:

- **The pieces.** `part-2-1-3.stl` is the second from the left, the first from the front and the third from the bottom. When one cut leaves parts that do not touch, the smaller ones end in `-loose-1`, `-loose-2` and so on. When the model is turned a quarter to need fewer pieces, `manifest.json` says `turned_on_the_bed`, and left and front are those of the turned model.
- **The pegs,** standing on a plate of their own.
- **`manifest.json`,** with the size of each piece and its place in the finished model, in millimetres.

Settings:

- `bed_width`, `bed_depth`, `bed_height`: how large a piece may be. Stay a little below the size of your printer, so that a brim still fits.
- `height`: height of the finished object in millimetres. Give it for a GLB or OBJ, which are seldom in millimetres.
- `peg_size` and `gap`: the thickness of the pegs, and the room around them. Raise `gap` when they are too tight.
- `pegs false`: flat faces without holes, to glue.

Each cut face gets two pegs where there is room, so that the pieces cannot turn. At least 1.2 mm of the model stays around every hole. A face that is too small or too thin gets one peg or none, and the run says how many have none. Hollow models with thin walls usually have no room, so glue them or make the pegs thinner.

The cuts are straight and evenly spaced. They do not avoid a face or other details, so look at the pieces before you print. The model has to be a closed solid: run `3d.mesh.repair` first if it has gaps. Colours are not kept.
