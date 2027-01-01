# Cut clips to the beat

`video.timeline.beat-edit` takes a folder of clips and a song and returns a finished edit. Every cut falls on a beat, the
shots get shorter where the music gets stronger, and of every clip the part that moves most is used.

```bash
bin/cw run video.timeline.beat-edit clips.zip --audio song.mp3 -o edit/
bin/cw run video.timeline.beat-edit clips.zip --audio song.mp3 --aspect 9:16 --pace fast --length 20 -o edit/
bin/cw run video.timeline.beat-edit clips.zip --audio song.mp3 --edit edit/cuts.json -o second/
```

- `--pace` sets the beats per shot in quiet, middle and strong music: `calm` is 16, 8 and 4, `normal` 8, 4 and 2, `fast`
  4, 2 and 1. `--beats-per-cut 4` uses the same number everywhere. No shot is shorter than `--shortest-shot` (0.4 s).
  That is judged on the beats or fixed times themselves. Every cut then moves to the nearest frame, so a shot can miss part
  of a frame: `--seconds-per-cut 0.4` at 24 frames per second gives shots of 10 and 9 frames in turn.
- `--order given` takes the clips by name, so number them. `energy` gives the clips that move most to the strongest music.
- Nothing is shown twice, no clip follows itself while another is left, and no shot runs over a cut that is already inside
  a clip. When the clips do not fill the length asked for, the work stops and the message says how far they go.
- `--start-at 32` begins the video at that second of the song. A song that goes on after the video is faded out.
- The song replaces the sound of the clips. `--keep-sound 0.3` leaves that sound under it.
- `--aspect` and `--fit` set the shape. The frame size and frame rate are those most of the clips have.

## Change the edit

`cuts.json` lists every shot: the `clip`, the second it is taken `from`, and its `start` in the video. Change any of them,
delete a shot, and give the file back with `--edit`. The edit is made again from the same clips and song, exactly as
listed; a start is only moved to the nearest frame.

## What it needs

Music with a steady beat. Speech, film sound and free playing are refused; `--seconds-per-cut 2` then cuts at fixed times.
Slow songs can be counted at double speed and very fast ones at half speed. The cuts are still on the beat or halfway
between two, but `--pace` then feels faster or slower than its name. The song is not split into verse and chorus: only
its loudness decides how strong a part is.

What moves most is not always what matters most: a shaking camera counts as movement. HDR clips are refused; convert them
first. The clips are encoded again.
