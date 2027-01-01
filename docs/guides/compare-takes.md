# Pick the cleanest of several takes

Put 2 to 24 takes of the same shot in one ZIP:

```sh
bin/cw run video.analyze.compare-takes conformance/fixtures/archive/takes.zip -o picked/
```

On Windows use bin\cw.cmd. `takes.json` holds the ranking and `takes.png` shows
three frames of each take next to its scores.

Name what matters most, and add the approved start frame if you have one:

```sh
bin/cw run video.analyze.compare-takes takes.zip --reference start.png --priorities "sharpness, reference" --reject-if "jumps" -o picked/
```

| Measure | What is measured |
| --- | --- |
| `sharpness` | fine edges against the contrast of the picture, in octaves; one less is half the edge strength |
| `steadiness` | distance from the smooth path of the camera, in percent of the picture width |
| `flicker` | brightness that jumps up and down from frame to frame, on a 0 to 255 scale |
| `glitches` | odd, repeated and jumping frames per second |
| `exposure` | percent of the picture that is pure black or white |
| `sound` | percent of sound samples in a flattened peak |
| `reference` | colour distance (Delta E) between the first frame and the reference picture |

Each measure is scored against the best take in the archive, and small
differences cost little. Measures count equally unless `priorities` names
them; those count three times. Equal scores share a rank. **A score of 100
means best of these takes, not good.** The measured values are in the report,
so you can judge for yourself.

`reject_if` removes takes with a fault: `glitches` (odd or repeated frames),
`jumps` (a cut or sudden change) or `clipped-sound`.

What it cannot tell you:

- Acting, timing, story, wrong hands or melted faces. Watch the best takes.
- Whether softness, darkness or shake was intended. A shallow focus shot looks
  softer than a deep one, so compare takes of the same framing.
- Repeated frames in a shot that hardly moves. Single repeats a few frames
  apart are treated as the cadence of the material, not as a fault.
- A measure that one take lacks, such as sound, is left out for every take and
  listed under `left_out`.
