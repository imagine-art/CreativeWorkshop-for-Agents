# Repair bad frames in a video

One broken picture, a flash of another shot or a stutter can spoil a clip that
is otherwise fine. This finds those frames and redraws only them, by moving the
good frames on both sides to where things should be at that moment.

```sh
bin/cw run video.restore.repair-frames clip.mp4 -o repaired/
```

On Windows use `bin\cw.cmd`. The folder gets the video and a JSON report. The
length, frame times and sound stay the same. If nothing needs repair, the video
is a byte-for-byte copy of your file. Otherwise the picture is encoded once
more, at high quality.

## Read the report

- `repaired` lists each run of redrawn frames, counted from 0, with its times.
  `neighbours_match` says how well the frames around it fit each other. Look
  closely at a repair with a low value.
- `left_alone` lists frames that look wrong but were not touched, with the reason.

## Choose the frames yourself

```sh
bin/cw run video.restore.repair-frames clip.mp4 -o repaired/ --find listed --times "1.24, f40-f42"
```

`f40` is a frame number and `1.24` a time in seconds. Use this for damage the
search misses. `--find glitches` or `--find repeats` looks for one kind only. A
higher `--sensitivity` finds smaller and fainter damage, and may also take a
blink or a flash for a glitch.

## What to expect

- Up to 3 bad frames in a row are redrawn, or up to 8 with `--max_gap`. Longer
  runs look less real.
- Fast, crossing movement, such as a flock of birds, can leave ghosts and torn
  edges in a redrawn frame. Check those by eye.
- A frame needs a good one on both sides. The first and last frames, frames
  beside a cut, and a bad frame next to another suspicious one can be left.
- Small damage in a shot that moves a lot can be missed.
- Animation that holds each drawing, long freezes and flashing lights are left.
- A frame that is missing from the file is not added, since that would change
  the timing.
- The new video has 4:2:0 colour. Transparency and subtitles are not kept.
  Interlaced video is refused. The limit is 10 minutes.

It runs on the CPU. On the Windows computer used for testing, a 10-second
1920 × 1080 clip at 24 fps with one bad frame took 35 seconds.
