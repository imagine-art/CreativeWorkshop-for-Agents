# Move the focus of a finished shot

Generated and phone clips are often sharp from front to back. This blurs what is
nearer or farther than the thing you choose, and can move the focus from one
thing to another during the shot, as a camera assistant would with a real lens.

```sh
bin/cw run video.effects.rack-focus clip.mp4 --points "0,0.3,0.5 2,0.7,0.4" -o pulled/
```

On Windows use `bin\cw.cmd`. Each point is `second,x,y`, where x and y run from
0,0 at the top left to 1,1 at the bottom right. This example starts on the thing
at 30% across and 50% down, and has moved to the second thing by 2 seconds. With
one point the focus stays on that thing and follows it as it moves.

The results are the video with its sound, and a preview that shows how near
everything was judged to be. Lighter is nearer, and green is in focus. Look at the
preview first when the wrong thing is sharp.

- `--amount` is the strength of the blur, from 0 to 1. Start with 0.5.
- `--pull` is how many seconds each move takes. `--ease` changes its speed on
  the way: `smooth`, `linear`, `slow-start` or `slow-end`.
- `--sharp_depth` keeps more in front of and behind the focus sharp. Raise it when
  half of a person is blurred.
- `--blades 6` turns blurred lights into hexagons. `--highlights 0` stops small
  lights from brightening.

## Limits

- One shot at a time, up to 60 seconds. A cut stops the run and names its second.
- Each point moves to the nearest frame, and that frame must exist. The last one
  begins a little before the video ends: at 1.917 s in two seconds of 12 frames
  per second. A point too close to the end is refused with that time.
- Points must be on things at clearly different distances.
- Nearness is estimated from the picture. Glass, mirrors, smoke and loose hair can
  be judged wrong, and paintings and screens can be read as real depth.
- It cannot sharpen what is already blurred in the source.
- It is slow. About one second of 960x1200 video took a minute and a half on an
  8-thread computer that was also doing other work.
- Titles in the picture are blurred with it. Add them afterwards.
