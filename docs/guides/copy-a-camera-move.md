# Copy a camera move from another video

You like how the camera moves in one shot and want the same movement in yours.
This measures the pan, tilt, zoom, roll and hand shake of a reference and moves
your video the same way, at the same moments. It is also a way to give
generated or tripod shots the movement of a real camera.

```sh
bin/cw run video.effects.copy-camera conformance/fixtures/video/clip.mp4 --reference conformance/fixtures/video/passer-by.mp4 -o moved/
```

On Windows use `bin\cw.cmd`. The result keeps the size, length, frame rate and
sound of your video. Only the movement comes from the reference, not its
picture. The two videos can have different sizes, shapes and frame rates.

- `--amount 0.5` copies half of the movement, `--amount 2` doubles it.
- `--part smooth` leaves out the trembling of the hand. `--part shake` copies
  only the trembling, which is useful for a shot that looks too steady.
- `--fit` decides what happens when the lengths differ. `hold` keeps the speed
  of the move and then stays where it ended (default). `stretch` makes the move
  last as long as your video. `back-and-forth` plays it forward and backward.
- `--edges mirror` keeps the picture at its size and fills the edges with a
  mirror image. The default enlarges the picture just enough that no empty edge
  shows. The report gives the factor as `enlarged`.

The second output is a report with up to 64 `keyframes`. You can change them by
hand and play them with `video.effects.camera-move --preset custom-path`. That
tool enlarges the picture a little more when the camera rolls.

## How exact it is

20 random moves over a made-up wall were filmed, compressed as H.264 and
measured. Five of them had motion blur. In the worst frame of all of them the
place was off by less than 0.12% of the picture's diagonal, the zoom by less than 0.35% and the roll
by less than 0.19 degrees. Real rooms with near and far things will be less exact.

## Limits

- This is a flat move. It shifts, enlarges and turns your picture. It does not
  look around objects, so a camera that walks through a room cannot be copied
  well.
- Use one shot without cuts in which most of the picture is background. A cut,
  a plain wall or a person who fills most of the picture is refused, with the
  time. A flash of up to a quarter of a second is bridged.
- If something large with a lot of detail moves in front of a plain background,
  its movement can be taken for that of the camera.
- If your own video already moves, the copied movement is added to that.
- With `--edges zoom-in`, a move is refused when hiding its edges would need the
  picture enlarged more than 3 times. This limit and `enlarged` are only about
  that extra crop. A zoom copied from the reference comes on top of it: a zoom
  from 1x to 2x copied with `--amount 2` ends at 4x, and that close the picture
  looks soft. The `zoom` of each keyframe holds both together.
- A 5-second 1080p video of 150 frames took 11 seconds on an 8-thread computer
  that was also doing other work.
