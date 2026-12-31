# Give a video the pixel sorting look

`video.effects.pixel-sort` takes every run of pixels whose brightness lies between two limits and puts it in order. Skies, skin and walls turn into smooth streaks that seem to drip, while dark outlines and bright lights stay where they are.

```bash
bin/cw run video.effects.pixel-sort clip.mp4 --low 0.3 --high 0.9 --amount 0.6 -o glitch.mp4
```

Size, length, sound and subtitles stay as they are.

## Settings

| Setting | Default | What it does |
| --- | --- | --- |
| `direction` | `vertical` | Streaks down the columns, or along the rows with `horizontal`. |
| `sort_by` | `brightness` | `hue` gives rainbow streaks, `saturation` goes from grey to vivid. |
| `low`, `high` | `0.25`, `0.8` | Only pixels with a brightness between these are sorted. A wider range gives longer streaks. |
| `reverse` | `false` | The largest value comes first, at the top or left. |
| `motion` | `stable` | `flow` moves the two limits up and down every four seconds, so the streaks grow and shrink. |
| `amount` | `1` | Share of the rows or columns that take part. Below 1, untouched lines show between the streaks. |

For a dark video lower both limits, and for a bright one raise them.

Every pixel of every frame is sorted, so this is slow: count on two or three frames a second for Full HD, and about ten for 960 by 540. Trim the clip first with `video.timeline.trim`. The longest side can be 4096 pixels.
