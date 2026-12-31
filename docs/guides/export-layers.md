# Save every Photoshop layer as its own PNG

Get the logo, buttons, characters or stickers out of a design as separate transparent
pictures, without Photoshop.

```sh
bin/cw run image.layers.export design.psd -o layers.zip
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

## What is in the ZIP

- One PNG per layer, named after it. Groups become folders: `Header/Logo.png`.
- Masks, opacity, shadows, strokes and colour overlays are part of the picture. A clipped layer is cut to the layer below.
- `layers.json` lists the layers from the top of the stack down, with their place (`x`, `y`), size, opacity
  and blend mode, so that the design can be put together again on a website, in a game or in a video.

## Adjust the result

- `size`: `layer` trims each picture (the default). `canvas` keeps the size of the whole design, so the pictures line up when stacked.
- `groups`: `merged` saves each outermost group as one picture, for example a button with its label.
- `hidden`: `true` also saves layers that are switched off.

```sh
bin/cw run image.layers.export design.psd -o layers.zip --groups merged --size canvas
```

## Good to know

- `layers.json` also has a `skipped` list, which says why a layer has no picture. Adjustment layers such as Curves
  change what is below them, so they have nothing of their own to save.
- Glows, bevels and satin are not drawn. A layer that uses them is saved without them, and `effects_not_drawn` names them.
- With `groups` set to `separate`, a mask or opacity set on the group itself is not applied to its layers. Use `merged` for that.
- A blend mode such as Multiply is listed, not baked in: a transparent PNG cannot hold it.
- For an Illustrator file, run `image.layers.to-psd` first.
