# Put a design on a product photo

Take a photo of an empty product, such as a box, a poster frame, a phone or a
mug, and mark where the design goes.

You have no photo? `design.compose.mockup` [shows your design on a 3D product](3d-product-mockup.md).

```sh
bin/cw run image.composite.mockup box.jpg --artwork label.png --corners "412,300 910,338 896,820 420,760" -o mockup.png
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

`corners` are the x,y positions of the area's top left, top right, bottom right
and bottom left corners. Most image viewers show the position under the
pointer. You can also use shares of the picture from 0 to 1. Points outside the
photo are fine if part of the product is cut off.

The design is stretched over the area, so make it with the same proportions as
the real label. Transparent parts of the design show the product.

## Mugs, bottles and cans

Give six points, clockwise: top left, **top middle**, top right, bottom right,
**bottom middle**, bottom left. The middle points say how much the edges bend.

```sh
bin/cw run image.composite.mockup mug.jpg --artwork logo.png --wrap 100 \
  --corners "128,130 326,163 601,150 583,578 333,606 151,533" -o mug-mockup.png
```

`wrap` is how far the design goes around the product, in degrees. A label that
covers everything you see from the front is close to 170. A small logo is
about 60.

## Light

| Setting | Default | What it changes |
| --- | --- | --- |
| `match_light` | `true` | The design gets the light and shadows of the product. Turn it off for a phone or TV screen. |
| `brightness` | `1` | Above 1 makes the design lighter, below 1 darker. |

Start with an empty product. Old lettering on it is read as shadow and shows
through. On clothes, the design gets the shadows of the folds but its lines
stay straight, so choose a photo where the cloth lies fairly flat. Fingers and
other things in front of the area are covered by the design.
For a video, use `video.composite.replace-surface`.
