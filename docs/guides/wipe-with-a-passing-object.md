# Wipe with a passing object

`video.transition.object-wipe` uses something that crosses the frame as the edge that reveals the next clip.

```sh
bin/cw run video.transition.object-wipe pass.mp4 --next next.mp4 -o wiped.mp4
bin/cw run video.transition.object-wipe pass.mp4 --next next.mp4 --object "40 10 80 120 at 0.5" -o wiped.mp4
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

## Settings

- `object` is `auto`, or a box and time as `x y width height at seconds`.
- `edge_softness` is the soft band behind the object, in pixels.
- `next_starts_at` is the time in the next clip where it begins.
- `blur_match` softens the next clip when it is sharper than the first.
- `sound` keeps the sound of the first clip.

Both clips must be the same picture size. If the object never crosses the whole frame, the run stops and says how far it got.

The camera must be still in the first clip, because `auto` finds the object by what changes from the first frame. For a moving camera, give `object` a box. The edge of the wipe is a straight line behind the object, so an object with a hollow or slanted back shows a little of the first clip next to it. Raise `edge_softness` to hide that.
