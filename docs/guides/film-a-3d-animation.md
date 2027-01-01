# Turn a 3D animation into a video

A GLB file can hold movement: a character that walks, a product that opens, a logo that unfolds. `3d.render.video` films it in soft studio light and makes an MP4 that plays anywhere.

![The Creative Workshop logo as a pocket knife, filmed from the front and from the side: six tools swing out of the handle one after another, stay open for a moment and fold away again.](film-a-3d-animation/multi-tool.webp)

```sh
bin/cw run 3d.render.video docs/guides/film-a-3d-animation/multi-tool.glb -o multi-tool.mp4
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

Camera, length and size are settings of `3d.render.animation`, which gives the film as numbered pictures. Put them together in a second step:

```sh
bin/cw run 3d.render.animation docs/guides/film-a-3d-animation/multi-tool.glb --view front --turn 360 --width 540 --height 960 -o frames.zip
bin/cw run video.frames.assemble frames.zip --fps 24 -o story.mp4
```

Use the same `--fps` in both steps, so that the movement keeps its speed.

## Move the camera

| Setting | What it does |
|---|---|
| `--view front` | looks from the front; also `back`, `left`, `right`, `top` and the normal `three-quarter` |
| `--turn 360` | the model turns around once while it moves; `-90` is a quarter turn the other way |
| `--framing all` | the camera stands still and the picture holds the whole movement |
| `--framing follow` | the camera goes along, for a character that walks away |
| `--framing start` | the model fills the picture at the start, and what flies off leaves it |
| `--framing end` | the same for the end, for parts that come together |

## Choose the part to film

- `--animation Walk` picks one animation by its name, `--animation 2` by its number. A file with several of them films the first and tells you the names of the others. If each one moves another part of the model, they all play together.
- `--start 1.5 --seconds 3` films three seconds from the middle. A film that is longer than the animation starts it again, so `--seconds 10` turns a short walk cycle into a long walk on the spot.
- Without `--seconds`, the film shows the animation once and stops just before it repeats. A walk cycle then loops without a jump.
- `--fps 12` halves the work for a test, or gives a hand-made look.

## Put it on another background

`--background "#1a0a4a"` changes the colour, `--shadow false` leaves out the shadow. With `--background transparent`, the film can lie on any page. MP4 has no transparency, so make a WebP of it:

```sh
bin/cw run 3d.render.animation docs/guides/film-a-3d-animation/multi-tool.glb --background transparent --fps 12 -o frames.zip
bin/cw run image.animated.assemble frames.zip --format webp --fps 12 -o overlay.webp
```

## What to expect

- **What moves in the file moves in the film**: parts, bones, shapes that blend, and colours and other values of a material.
- **Lights and cameras in the file are left out.** Every model gets the same studio, so a series of films looks alike.
- **Only GLB and GLTF hold movement.** FBX and BLEND files have to be exported as GLB first.
- **Time.** A frame of 512 by 512 pixels takes a few seconds on an ordinary computer without a graphics card, so ten seconds of film can take a quarter of an hour or longer. Try a small size and few frames first. One film can have up to 3600 frames.
