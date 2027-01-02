# Place sounds on visible hits

`video.audio.sync-hits` finds visible impacts in a clip and places your own sounds on those frames. A stronger hit is louder. Camera shake and a smooth pan are not hits.

It finds the part that moves against the rest of the scene, light or dark, and follows how high it is. A hit is a fast fall that turns back up, or that stops at once.

```sh
bin/cw run video.audio.sync-hits bounce.mp4 --sounds hits.zip -o hits/
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

## Settings

- `area` limits the search to a box
- `sensitivity` catches smaller hits when it is higher
- `minimum_gap` is the shortest time between hits
- `variation` changes the level from hit to hit
- `times` places sounds at times you give, instead of finding hits
- `background` keeps or replaces the original sound
- `volume` is the level of the placed sounds

## Limits

- The ZIP must contain at least one 16-bit WAV file.
- A clip with no clear impact is refused, unless you give times.
- One thing is followed at a time. If several things move, put `area` around the one to hear.
- Only falls are found. A clap, a punch from the side or footsteps need `times`.
- A moving camera is followed when it pans or shakes, not when it zooms or turns.
- A thing that lands right at the bottom edge of the picture can be missed.
