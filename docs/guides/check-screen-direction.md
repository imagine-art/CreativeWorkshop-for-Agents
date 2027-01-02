# Check screen direction across cuts

If someone walks to the right in one shot and to the left in the next, they seem to have turned around. `video.analyze.screen-direction` finds those cuts.

```sh
bin/cw run video.analyze.screen-direction scene.mp4 -o direction/
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

It finds the cuts itself, so give it an edited video. The camera's own movement is taken out first. A pan by itself has no direction, and a runner the camera follows still counts as moving.

## What you get

- `screen-direction.json` lists each shot with its times and direction, and each warning with the time of the cut
- `screen-direction.png` shows one picture per shot with an arrow; a warned shot is framed in red

## Settings

- `sensitivity` catches smaller movement when it is higher
- `minimum_shot` leaves shots with fewer frames than this unmeasured

## Limits

- A warning is a place to look, not a mistake. A chase or a change of place can reverse on purpose.
- It doesn't know who is who. Two different people walking towards each other also give a warning.
- A shot where the movement is small, mixed or fills the frame is marked `not measured` and skipped.
- Only hard cuts are found. Shots joined by a fade or a dissolve are read as one.
- A flash, or a caption panel that covers the picture, can be counted as a cut.
