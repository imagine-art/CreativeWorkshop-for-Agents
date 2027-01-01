# Turn a photo into a cartoon

`image.convert.cartoon` turns a photo into a cartoon. It smooths fine texture while keeping edges, then fills
the picture with a small set of solid colours taken from the photo. Small speckles join the areas around them,
while dark details such as eyes and noses are kept. Dark outlines follow the boundaries between colours, the
main contours of the photo and the edge of a transparent cutout. The same input and settings always give the
same result.

```bash
cw run image.convert.cartoon photo.jpg -o cartoon.png
cw run image.convert.cartoon portrait.jpg --style portrait --colors 14 -o portrait-cartoon.png
cw run image.convert.cartoon pet.jpg --style bold --colors 6 --outlines bold --ink black -o bold-cartoon.png
cw run image.convert.cartoon photo.jpg --style retro --ink brown -o retro-cartoon.png
cw run image.convert.cartoon cutout.png --background white -o cutout-on-white.png
```

| Setting | Default | What it does |
|---|---|---|
| `style` | `classic` | `classic`: balanced flat colours and outlines. `bold`: fewer, larger regions and thicker outlines. `portrait`: keeps more small features and draws fewer lines across subtle skin tones. `retro`: warm, slightly faded solid colours. |
| `colors` | `10` | A whole number from 2 to 32. The most fill colours to use; a simple picture may use fewer. Outlines, their soft edges and a white background can add other colours. |
| `detail` | `0.5` | From `0` (simplest shapes) to `1` (most small areas and inner outlines). |
| `outlines` | `medium` | `none`, `thin`, `medium` or `bold`. The width grows with the size of the picture. |
| `ink` | `dark` | `dark`: nearly black. `black`: pure black. `brown`: dark brown. |
| `vibrance` | `0.65` | `0` gives a grey cartoon, `0.5` keeps the photo's colour strength and `1` makes colours more vivid. |
| `background` | `preserve` | `preserve` keeps the original transparency. `white` composites transparent parts onto opaque white. |

The result is an 8-bit PNG with the same dimensions as the upright input. Photos stored sideways are turned
using their orientation tag. Colour profiles and print resolution are kept. Fully transparent pictures are
refused, and colours hidden under fully transparent pixels do not affect the cartoon. A picture of a single
flat colour stays flat and returns a warning.

## Outline width on small pictures

`outlines` accepts `none`, `thin`, `medium` or `bold`. Width grows with the longer side of the picture, and the
`bold` style draws wider outlines while the `portrait` style draws narrower ones. All outlines have soft,
anti-aliased edges. On small pictures, rounding alone would make several settings draw the same single line,
so the settings use different coverage instead:

- `thin` draws a lighter line with 60% ink coverage when its nominal width is 1 pixel. The coverage rises
  gradually to 100% at a nominal width of 1.5 pixels; above that it widens as usual.
- `medium`, the default, draws a solid line along the detected edge and widens when its nominal width exceeds
  1.5 pixels.
- `bold` always spreads ink onto the pixels next to the detected edge, using a minimum coverage radius of
  1.5 pixels, and widens further on larger pictures.

For example, on a 400 × 300 picture with the `classic` style, thin outlines are lighter, medium outlines are
fully dark, and bold outlines are wider. Choose `none` to draw no outlines. A picture with no visible edges,
such as a single flat colour, looks the same with every setting. On an extremely small picture, medium and
bold can still look the same if the whole picture is already covered by ink. The returned `outline_width`
is the nominal width in pixels, at least 1 whenever outlines are enabled, so on tiny pictures it can be the
same for settings that now draw differently.

To make a neutral grey cartoon, set `vibrance` to `0` and use `dark` or `black` ink. This works with every
style, including `retro`, whose warm tint fades away as vibrance approaches 0. `brown` ink remains brown.

## Choosing another art effect

- `image.convert.coloring-page` makes black outlines on white paper for colouring by hand.
- `image.convert.paint-by-numbers` makes a numbered page with a colour key.
- `image.adjust.posterize` reduces the tones of each colour channel without joining areas or drawing outlines.
- `design.comic.page` lays out finished pictures into comic panels.

## Limits

Pictures longer than 1200 pixels are analysed on a reduced copy, and the solid regions and outlines are then
drawn at the original size. Very small details may disappear in that reduction. Animations and files with several pages are rejected; choose one still picture before converting. A 16-bit input is saved as an
8-bit PNG, which is enough for the limited set of cartoon colours.
