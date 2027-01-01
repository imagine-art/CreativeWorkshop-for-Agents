# Straighten a crooked photo or scan

```sh
bin/cw run image.geometry.straighten beach.jpg -o level.png
bin/cw run image.geometry.straighten facade.jpg --lines upright --corners mirror -o level.png
bin/cw run image.geometry.straighten receipt.png --max_tilt 30 --corners transparent -o level.png
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

This looks for the long straight lines of the picture: a horizon, the edge of a
table, walls, door frames, lines of text. It measures how far they lean and
turns the picture back by that amount, to a tenth of a degree.

- **`lines`** says which lines to trust. A horizon is `level`, a building is
  `upright`. Use `upright` for a tall building seen from below, where the level
  lines run off to the side, and `level` for a wide room, where the walls lean
  towards each other. `both` suits most pictures.
- **`max_tilt`** is the largest lean that counts as a mistake. A roof or a
  hillside leans on purpose. Keep the limit below such lines, or they are made
  level instead of the horizon.
- **`corners`** decides what happens to the empty corners that turning leaves.
  `crop` cuts them away and keeps the shape of the picture, so a 3:2 photo stays
  3:2 and gets a little smaller. `mirror` keeps the size and fills the corners
  with the mirrored picture, which suits sky, water and walls. `transparent`
  cuts nothing off and returns a larger picture with clear corners.

Transparency, the colour profile and the print size stay.

A picture without clear straight lines, such as a portrait, clouds or a round
logo, is returned as it is, with a note. Nothing is turned on a guess.

- Turn by a known amount with `image.geometry.rotate`.
- A page photographed from the side also gets narrower towards the back.
  `document.scan.from-photo` finds its corners and flattens it. Mark the
  corners of anything else with `image.geometry.perspective`.
- For a scanned PDF, use `document.scan.cleanup`.
