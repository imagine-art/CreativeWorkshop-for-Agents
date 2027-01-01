# Check a video for dangerous flashing

Fast flashing can trigger seizures in people with photosensitive epilepsy. `video.analyze.flashing` checks a video
against the limits of [WCAG 2.2, success criterion 2.3.1](https://www.w3.org/WAI/WCAG22/Understanding/three-flashes-or-below-threshold.html).
Use it before you publish a video with strobes, quick cuts, glitches, explosions or lightning.

```bash
bin/cw run video.analyze.flashing trailer.mp4 -o flashing.json
```

`passes` is `false` when more than three flashes fall within one second on more than a quarter of any 10 degree part
of the view. `intervals` then lists when, and whether the cause is `brightness` or a saturated `red`:

```json
{"passes": false, "most_flashes_per_second": {"brightness": 8.0, "red": 0.0},
 "intervals": [{"kind": "brightness", "start_seconds": 4.1, "end_seconds": 5.9}]}
```

An interval runs from the first to the last change that counts. To repair it, slow the flashes
down, lower their contrast or make them smaller, and check the new file again. Half a flash in
`most_flashes_per_second`, such as 3.5, is a change that has not returned yet. It is above the limit.

- The video is judged as if it fills the screen, as WCAG asks. A video that fails may pass in a small player.
- Fine patterns, film grain and noise are averaged out, because WCAG leaves them out.
- A clip that repeats, such as a GIF, can also flash where it starts again. Join two copies with
  `video.timeline.concat` and check the result.
- A video that is damaged or cut off is refused, because nobody can tell what the missing part shows.
- HDR video is measured as if it were ordinary video.

This is a technical check, not a medical one or a broadcast certificate. It does not look for striped patterns, which
can also trigger seizures, and some people react to flashing below these limits.
