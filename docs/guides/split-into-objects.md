# Split a picture into all its objects

```sh
bin/cw run image.segment.everything photo.jpg -o objects.zip
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

You do not have to name or click anything. The ZIP has:

- `objects/001.png` and so on: each object on a transparent background, the largest first
- `rest.png`: what no object covers
- `overview.png`: the picture with every object tinted. Look at this one first.
- `map.png`: each pixel holds the number of its object, and 0 is the rest. It looks almost black.
- `objects.json`: the place and size of each object, in pixels

Every pixel belongs to one object only. A badge on a jacket is its own object, and the jacket has a hole there.

## Get more or fewer

- `--detail few` finds the main areas and leaves their parts out. `--detail many` looks closer for small things.
- `--minimum_size 1` leaves out anything smaller than one percent of the picture.
- `--most 10` returns only the ten largest.
- A part that one of these leaves out stays with the smallest object around it. So `--most 1` gives one whole object.
- In a picture with transparency, only what can be seen counts for these limits.

## Put the parts back together

`--size canvas` saves every PNG at the size of the picture, so that they stack in place in any editor or video program.
The edges of the objects are soft in a picture that is more than 1024 pixels wide or high. Stacked PNGs can then be slightly
see-through where two objects meet. Put the original picture below them to hide it, or use `map.png`, which gives each
pixel to exactly one object.
Without it, each PNG is trimmed, and `x` and `y` in `objects.json` say where it goes.

## Good to know

- People often come out in parts, such as hair, face and jacket. To cut out the main subject in one piece, use
  `image.segment.subject` or `image.background.remove`.
- Something the model is not sure of stays in `rest.png`.
- What lies behind an object is not filled in.
- It runs on the processor. On a computer with four cores, a photo takes about 20 seconds with `few`, 40 with
  `normal` and two minutes with `many`. A very large photo takes longer. It needs about 1.5 GB of memory.
- The first run downloads about 280 MB of models, and PyTorch. Later runs work offline.
