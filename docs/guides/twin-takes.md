# The same person twice in one shot

Use this when one actor plays both people in a scene. Film the scene twice without moving the camera, with the actor in a different place each time. The tool puts both takes into one picture.

```sh
bin/cw run video.composite.twin-takes conformance/fixtures/video/twin-first.mp4 --second conformance/fixtures/video/twin-second.mp4 -o together/
```

It works out what the empty room looks like and finds the person in each take as whatever differs from it. Then it looks for a line from top to bottom that touches neither person. One still line is used for the whole shot when there is one. Otherwise the line moves, slowly, to stay between them. A small nudge of the camera between the takes and a change in light are corrected in the second take.

## What to expect

The example is a made-up room, filmed twice. Two figures walk to the right, and no still line keeps both whole. The second take is darker and its camera had moved by about 3 pixels. A figure counts as cut when less than 90% of its coat is visible.

| | Frames with a cut figure, out of 36 | Difference from the ideal picture, out of 255 |
|---|---|---|
| Straight join at 50% of the width, nothing corrected | 29 | 12.60 |
| Best of four straight joins (30%, 40%, 50% and 60%) | 27 | 10.88 |
| After `video.composite.twin-takes` | 0 | 2.22 |

In the result the join moves from 36% to 68% of the width. The video encoding is part of the last figure. Real rooms with moving shadows and automatic exposure will match less well.

## Settings

- `--offset 1.5` starts the second take 1.5 seconds into the first one. `--offset -1.5` starts it 1.5 seconds earlier. Use it to time a conversation. The result covers the time the takes share.
- `--sides first-left` says which side the person in the first take is on, if the automatic choice is wrong.
- `--join-at 0.5` uses a straight join in the middle instead of looking for one. Nobody is refused then, but the report lists the moments when somebody is cut in `touched_moments`.
- `--softness 3` makes the join softer. It needs more free room between the people.
- `--match-light false` keeps the light of the second take as it was filmed.
- `--sound first` keeps the sound of one take. `both` mixes them, `none` leaves it out.

If the two people meet or pass each other, the tool stops and gives the times. Trim the takes, or change `--offset` so they are not in the same place at the same moment.

## Limits

- Each take needs a still camera, at the same picture size and with the same zoom. A shift of up to 6% of the width between the takes is corrected. A moving camera is refused.
- The takes may share 5 to 1,800 frames, up to 60 seconds, from 64 pixels a side up to 4K.
- People must stay on their own side of each other. They cannot touch, hug or walk in front of one another.
- Shadows and reflections that reach across the join are cut there. Curtains, screens or passers-by that change count as part of a person.
- Clothes that match the wall behind them can be missed.
- One light correction is used for the whole take, so clouds passing during a take stay visible.
