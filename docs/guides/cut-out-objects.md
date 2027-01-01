# Cut an object out of a photo

Name it:

```sh
bin/cw run image.segment.text street.jpg --objects "red car" --result cutout -o car.png
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

Every match is selected together, and several names go in one list: `--objects "dog, red car"`. Leave out
`--result cutout` to get a black and white mask instead, and add `--invert true` to select everything except the
objects. If the photo has none of them, it says so instead of returning an empty picture.

## When a name is not enough

Point at the object, or draw a box around it. Positions are x,y in pixels, or shares of the picture from 0 to 1.

```sh
bin/cw run image.segment.prompt street.jpg --points 0.4,0.6 --result cutout -o car.png
bin/cw run image.segment.prompt street.jpg --box "0.25,0.5 0.6,0.8" -o mask.png
```

- One click can mean a part or the whole, such as a window or the car. Choose with `--extent part` or `--extent whole`.
- If the selection takes too little, click on the missing part as well: `--points "0.4,0.6 0.5,0.55"`.
- If it takes too much, click there with `--exclude 0.7,0.3`.

## Good to know

- Names are in English, a few words each. A more exact name often helps: "pickup truck" instead of "truck".
- Lower `--confidence` if something is missed. Raise it if other things are selected too.
- A long object can lose an end when it is selected by name. Drawing a box around it fixes that.
- For hair and fur around one main subject, `image.background.remove` is finer.
- It runs on the processor, in about ten seconds a photo. The first run downloads about 900 MB of models and PyTorch.
  Later runs work offline.
