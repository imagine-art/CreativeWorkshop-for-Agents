# Make a drawing dance

Draw a character on paper, take a photo of it, and it gets up and dances. It
needs one picture. There is nothing to cut out, no joints to place, no account
and no model to train.

```sh
bin/cw run animation.rig-2d.from-image drawing.jpg -o dancing/
```

On Windows use `bin\cw.cmd`. The folder gets the video and `joints.json`.

![One drawing and four moments of its dance](make-a-drawing-dance/output.jpg)

Without other settings the character dances a medley for eight seconds. Choose
one move with `--move`:

| `--move` | What it does |
|---|---|
| `medley` | several moves one after the other (default) |
| `wave`, `cheer`, `jump`, `jacks`, `march`, `flap` | simple moves for every character |
| `groove`, `disco`, `floss`, `robot` | dances |
| `idle` | breathes and looks around, for a character that waits |

`--tempo` is the speed in beats a minute. Set it to the tempo of your music and
every step lands on a beat. `--shape portrait` makes a video for phones.

## Put the character somewhere else

The paper stays as it is, with everything else that is drawn on it. Behind the
character it is filled in.

```sh
bin/cw run animation.rig-2d.from-image drawing.jpg --background "#8FD3FF" -o blue/
bin/cw run animation.rig-2d.from-image drawing.jpg --background transparent -o sticker/
```

`transparent` gives a WebM for websites. For a video editor add
`--transparent mov`. A character that is already cut out, as a PNG without a
background, stands on white paper unless you choose something else.

## If it picks the wrong joints

`joints.json` holds the place of every joint: from 0 at the left to 1 at the
right, and from 0 at the top to 1 at the bottom of your picture. Correct the ones
that are wrong and run it again with the file:

```sh
bin/cw run animation.rig-2d.from-image drawing.jpg --joints dancing/joints.json -o fixed/
```

## Limits

- One character for each picture. If there are several, the largest one dances.
- It works best when the arms and legs do not touch each other or the body. A
  limb that is not visible stays still, and a warning says which one.
- Characters without arms or legs, like a ghost, bend and hop.
- It is flat, like a paper puppet. In these dances it always faces you.
