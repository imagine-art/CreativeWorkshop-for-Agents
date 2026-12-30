# Show a whole jump or throw in one picture

Film someone jumping, a skate trick or a thrown ball, and get one photo with the
subject at several moments of the action.

```sh
bin/cw run video.frames.action-photo jump.mp4 -o jump.png
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

## Film it so that it works

- Keep the camera still: a tripod or a wall. A hand-held clip is refused.
- One subject that moves across the picture, side to side rather than towards the camera.
- A subject that stands out from the background, in even light.
- Keep moving. Whoever stands in one place for half the clip becomes part of the background.

## Adjust the result

- `moments`: how many times the subject appears (5 by default).
- `start` and `end`: the seconds where the action happens, to leave out the walk-up.
- `spacing`: `distance` keeps the copies evenly apart; `time` shows where the movement was slow and fast.
- `fade`: try 0.6 to make earlier moments see-through.
- `threshold`: raise it if shadows or leaves appear, lower it if parts of the subject are missing.

Where two copies overlap, the later one is on top.
