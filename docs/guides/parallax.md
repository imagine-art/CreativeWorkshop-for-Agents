# Turn a photo into a 3D photo video

A still photo starts to move as if the camera moved around it: near things travel further than far ones.

```sh
bin/cw run image.social.photo-3d portrait.jpg -o out/
```

`out/` holds the video and the depth map that was used. The first step estimates how near each part of the
photo is (`image.analyze.depth`), the second moves the camera (`image.effects.parallax`).

## Choose the move

Run the second step on its own to try moves without estimating the depth again:

```sh
bin/cw run image.effects.parallax portrait.jpg --depth out/portrait.depth.png --motion orbit -o orbit.mp4
```

| Setting | What it does |
|---|---|
| `motion` | `sway` (side to side), `rise` (up and down), `orbit` (an ellipse), `push-in` (towards the picture) |
| `strength` | 0 to 1. Start at the default 0.5 |
| `focus` | the depth that stays in place: 0 is the farthest, 1 the nearest |
| `duration`, `fps`, `size` | length, smoothness and longest side of the video |

In `push-in`, only points nearer than `focus` grow. Points at `focus` keep their size and points farther
away shrink, so the background seems to move back. Set `focus` to 0 if nothing should shrink.

`sway`, `rise` and `orbit` make one whole turn, so the video can play on repeat without a jump.

You can paint or edit the depth map yourself. Brighter is nearer, and it must have the same shape as the photo.

## Check the result

Watch the edges of the subject. The photo is enlarged just enough that its borders never come into view.

## Limits

- There is nothing behind the subject in a single photo, so the background next to an edge is stretched.
  Lower `strength` if it shows. Thin things such as loose hair take their surroundings with them.
- Glass, mirrors and smoke often get a wrong depth.
- The video is silent and in standard colour: a wide-gamut colour profile is not carried over.
- Animated pictures are refused.
