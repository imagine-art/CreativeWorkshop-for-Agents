# Turn a picture into a maze

![A cat, the maze in its shape, and the way through](picture-maze/example.png)

```sh
bin/cw run image.convert.maze cat.png -o cat-maze/
bin/cw run image.convert.maze logo.png --squares 50 --difficulty hard --tint true -o logo-maze/
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

You get a PDF to print, with the maze on the first page and the solution on the
second, and both drawings as SVG for a poster or worksheet of your own. There is
always one way in, one way out, and exactly one way between them.

- **Picture:** a logo, silhouette or drawing on a see-through or plain background
  works best. To make a maze of a person or a pet in a photo, take the background
  away first with `image.background.remove`. The outline of a drawing must be closed.
- **For whom:** 12 to 15 squares suit small children, 30 most people, and 60 or
  more take patience. `difficulty` decides how long and winding
  the way through is.
- **Fine parts:** ears, tails and thin letters need more `squares`. Parts that do
  not touch the rest are left out, and the result says so.
- **Rings and letters such as O:** on a plain background, set `holes` to `true`
  to keep the middle empty. In a drawing with white eyes, leave it off.
- **Colours:** `tint` shows the picture palely behind the maze.
- **A class full of mazes:** another `seed` gives another maze in the same shape.
