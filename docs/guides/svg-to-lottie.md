# Turn an SVG into Lottie

`vector.convert.to-lottie` writes a logo, icon or illustration as a Lottie file with real, editable shapes. The
drawing stands still: add the motion in a Lottie editor, or use it as it is where an app only takes Lottie.

```sh
bin/cw run vector.convert.to-lottie logo.svg -o logo.json
bin/cw run vector.convert.to-lottie logo.svg --seconds 5 --fps 60 -o logo.json
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

The `id` of a path or group in the SVG becomes its name in the Lottie file where it can, so parts are easy to find.
Text becomes shapes, and pictures inside the SVG are kept. Gradients, dashes, clips, masks, transparency and blend
modes are carried over.

Lottie has no place for some things. They are left out, and a warning says which: filters such as blur and shadow,
patterns, repeating gradients, and motion that is already in the SVG.
