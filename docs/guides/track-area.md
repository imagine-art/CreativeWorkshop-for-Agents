# Hide a number plate, screen or logo that moves

`video.analyze.track-area` follows a part of the picture that you mark once and writes where it is over time.
`video.effects.hide-areas` then blurs, pixelates or covers it.

## 1. Mark the thing

Take a still at a moment where it is sharp and fully in the picture:

```bash
bin/cw run video.frames.thumbnail drive.mp4 --time 4.2 -o still.png
```

Read two opposite corners of a box around it from the still, in pixels (or as shares of the picture, 0 to 1).
Draw the box around the whole thing with its edges: edges and lettering are what gets followed.

## 2. Follow it

```bash
bin/cw run video.analyze.track-area drive.mp4 --box "812,540 1010,600" --at 4.2 -o plate.json
```

It is followed forwards and backwards from that moment. The result has one area for each unbroken stretch:

```json
{"areas": [{"id": 1, "from": 0.0, "to": 6.1, "boxes": [[0.0, 0.41, 0.52, 0.1, 0.06]]}],
 "lost": [{"from": 6.133, "to": 9.967, "why": "left the picture"}]}
```

Each box is seconds, x, y, width and height, as shares of the picture.

## 3. Hide it

```bash
bin/cw run video.effects.hide-areas drive.mp4 --areas plate.json -o safe.mp4
```

## Check `lost` before you share the video

Where the thing is covered, leaves the picture or the view cuts away, no box is written, because a guessed
box would hide the wrong place. Those times are listed in `lost`. Watch them in the result. If the thing is
still visible there, mark it again at that time, run the tool a second time and hide those areas too.

It is taken up again only where it looks clearly like the thing you marked. If two places look alike, neither
is chosen.

## Limits

- One thing per run. For two plates, run it twice and hide the second on the result of the first.
- The box turns and grows with the thing but stays upright, and does not follow a strong change of angle
  such as a phone turning edge-on. `hide-areas` hides a margin around each box (`--grow`).
- A screen whose content keeps changing can make the box drift outwards by a few pixels.
- A thing with no detail, such as a plain one-colour patch with no edges, cannot be followed.
- After a loss, a thing that returns turned or at a very different size may not be found.
- Expect about the length of the video to process 1080p footage, longer while the thing is missing. Pictures
  before the marked time are kept on disk next to the output while it runs, so mark near the start of a very
  long video.
