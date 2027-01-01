# Find impact frames for sound effects

```sh
bin/cw run video.analyze.impact-cues clip.mp4 -o cues
```

On Windows use bin\cw.cmd. The result folder holds `impact-cues.json` and
`impact-cues-labels.txt`. In Audacity, choose File > Import > Labels to put the
labels on a track next to the sound.

Each cue has a frame number counted from 0, a time in seconds from the first
picture, an intensity from 0 to 1 and a kind:

- `impact`: something moving turns back the other way, like a ball hitting the ground.
- `sudden-stop`: movement that was going on ends abruptly and stays still.
- `whip-pan`: the whole picture suddenly jerks, as in a fast camera swing.
- `flash`: the picture briefly gets much brighter or darker and then returns.

Hard scene cuts are not cues. They are listed under `scene_cuts` and skipped.

```sh
bin/cw run video.analyze.impact-cues clip.mp4 --sensitivity 0.8 --minimum-gap 0.3 \
  --kinds impact,sudden-stop --region 0.1,0.2,0.6,0.7 -o cues
```

Raise `sensitivity` to catch weaker peaks. `minimum-gap` is the shortest time
between two cues. `region` limits the analysis to part of the picture.

The cues come from visible motion, so a sound that makes no visible change is
not found. Very slow reversals, motion blur and heavy compression noise can
shift a cue by a frame or two. Clips shorter than 4 pictures return no cues
and a warning.
