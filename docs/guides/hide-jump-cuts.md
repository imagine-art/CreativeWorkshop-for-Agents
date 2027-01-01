# Hide jump cuts

When you cut a pause or a mistake out of someone talking, the head jumps. This
moves the picture smoothly from one side of the cut to the other, so the two
pieces look like one take.

```sh
bin/cw run video.transition.hide-jump-cut talk.mp4 -o smooth/
```

On Windows use `bin\cw.cmd`. Edit first, then run this on the finished cut. The
result is an MP4 with the same size, length, frame rate and sound, so words,
music and captions stay in step. `cuts.json` lists what was hidden.

Jumps are found by themselves. Cuts to another scene are left as they are.

## Choose the cuts yourself

Give the times in seconds if a small jump is missed, or if only some should be
hidden:

```sh
bin/cw run video.transition.hide-jump-cut talk.mp4 --cuts "2.4, 7.15" -o smooth/
```

A time may be up to two frames off.

## Faster or slower

`--duration` is how long the movement lasts, 0.3 seconds unless you change it.
Use 0.15 to 0.2 when words start right at the cut, so the lips are redrawn for
less time. Use 0.4 or more when the head moves far.

## Limits

- It works best when the camera stands still and the person is in nearly the same
  place on both sides. A big move, a turned head or a hand that is only on one
  side can look stretched or see-through for a few frames.
- While the picture is redrawn, the lips move from one shape to the other and do
  not follow the words.
- Cuts less than about five frames apart are not found. Give their times.
- Something that suddenly appears, such as a title, can be taken for a jump. Give
  the times of the real cuts then.
