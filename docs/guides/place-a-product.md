# Place a product in a scene

Put a product cut-out into a room, a table or a street. The product stands on
the ground, casts a shadow away from the light, and can pick up a faint floor
reflection.

```sh
bin/cw run image.composite.place-product bottle.png --background room.jpg -o placed/
```

On Windows use `bin\cw.cmd`. The result is a PNG the size of the scene.

`--height 0.4` sets how tall the product is. `--position 0.5,0.8` is the spot
under the product. `--ground line,0.8` is a level floor. Four corners describe
a floor seen in perspective.

`--light auto` reads the brighter side of the scene. `--light 180` means the
light comes from the left, so the shadow falls to the right.

`--match_color 0` leaves the product pixels. `--keep_brand_colors true` matches
brightness and keeps the product hues.

This is not a mockup: a mockup puts artwork onto a product. Here the product
goes into the scene.

## Limits

- The product needs a transparent background.
- A tiny cut-out, under 16 pixels of visible product, is refused.
- Glass, thin handles and hair can leave a hard edge.
- The floor is a plane. Stairs and cluttered tables are only approximate.

The shadow is the product's outline laid on a flat floor. It does not climb a
wall or bend over other objects, and nothing in the scene can stand in front of
the product. `--light auto` only compares the bright and dark sides of the
scene, so give the angle when you know it.
