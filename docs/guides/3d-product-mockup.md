# Show a design on a 3D product

Give a design, a logo or a screenshot. You get a studio picture of it on a realistic
product, and the product itself as a 3D model. You need no product photo.

![A website on a phone and a laptop, and a logo and a cover on a mug, a paper cup, a can, a bottle, a box, a bag, a book, business cards and a poster](3d-product-mockup/products.webp)

```sh
bin/cw run design.compose.mockup docs/brand/mark.png --product mug -o mug/
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

The folder `mug` now holds the picture (`mark.image.png`) and the 3D model
(`mark.model.glb`).

![A logo on a T-shirt, a sports bag and a tote bag, a website on a computer screen, and a poster design on a billboard](3d-product-mockup/more-products.webp)

## Products

| `product` | Good for |
| --- | --- |
| `shirt`, `tote`, `duffel` | logos and prints on fabric |
| `mug`, `cup`, `can`, `bottle` | logos and wraparound designs |
| `box`, `bag`, `book`, `card`, `poster`, `billboard` | finished designs: the product takes the shape of your design |
| `phone`, `laptop`, `monitor` | screenshots; a wide picture turns the phone on its side |

A `tote` is a cotton bag, a `duffel` is a sports bag, a `bag` is a paper bag, and
a paper `cup` has a lid. The products have their real size, so a mug and a can
from two runs fit together in one 3D scene.

## Your design

**A logo** with a see-through background is placed with room around it, on white
or on a dark product, whichever lets it stand out. Choose another colour with
`color`, and make the logo smaller or larger with `size`:

```sh
bin/cw run design.compose.mockup docs/brand/mark.png --product bottle --color "#ffb52e" --size 0.5 -o bottle/
```

The shirt and the two fabric bags are cut and sewn from flat pieces and then fall
into place, so the folds are those of real fabric, and your design folds with it. A tote
is natural cotton for a logo, or any `color` you choose:

```sh
bin/cw run design.compose.mockup docs/brand/mark.png --product shirt --color "#16161d" -o shirt/
```

A QR code on a cup, can, bottle or `duffel` needs a `size` of about 0.45. A larger
one bends too far round the product to be read.

**A full design** is shown whole. If the area has another shape, the rest takes
the colour of the edge of your design. A design that nearly fits, such as a
screenshot of another phone, continues to the edge without a bar. `--fit fill`
covers the area and cuts what is too much.

**A wide design** can go all the way round a mug, cup, can or bottle:

```sh
bin/cw run design.compose.mockup label.png --product can --fit around -o can/
```

These proportions fit without a rest, width by height:

| | Front | All the way round |
| --- | --- | --- |
| `mug` | 1 : 1 | 2.9 : 1, from one side of the handle to the other |
| `cup` | 1 : 1 | 3.2 : 1 |
| `can` | 2 : 3 | 1.6 : 1 |
| `bottle` | 3 : 5 | 1.9 : 1 |

A design that is wide enough goes round by itself.

## The picture

- `view`: `front`, `left`, `right` or `above`. Without it, the camera stands where
  the product looks best.
- `background`: a hex colour or `transparent`. Without it, you get a pale tint of
  your design.
- `shadow`: `--shadow false` leaves it out.
- `width` and `height`: up to 4096. The picture above needed about 40 seconds for
  each product at 1024 by 1024 on four processor cores.

## Use the 3D model

The model works in websites, games and 3D programs. The picture shows exactly this
model, so you can make more pictures or a turning video of it:

```sh
bin/cw run 3d.render.turntable mug/mark.model.glb -o mug.mp4
```

The video takes several minutes without a graphics card.

You already have a photo of your product? Then
[put the design on the photo](product-mockup.md).
