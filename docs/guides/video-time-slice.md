# Create a time-slice composite photograph from video

`video.frames.time-slice` samples progressive slices across a video's duration and stitches them into a single slit-scan / time-slice composite PNG. Ideal for day-to-night timelapses, sky transitions, and motion-progression art.

## Settings

| Setting | Type | Default | Description |
| --- | --- | --- | --- |
| `slices` | integer (2–240) | `24` | Number of evenly spaced time slices sampled across the clip. |
| `direction` | enum | `left-to-right` | Slice progression direction: `left-to-right`, `right-to-left`, `top-to-bottom`, `bottom-to-top`, or `diagonal`. |
| `feather` | integer (0–64) | `0` | Blend width in pixels across adjacent slice boundaries (`0` for crisp cuts). |
| `max_width` | integer (64–3840) | `1920` | Maximum output image width in pixels while preserving aspect ratio. |
| `start_fraction` | number (0.0–0.95) | `0.0` | Normalized start position within the video duration. |
| `end_fraction` | number (0.05–1.0) | `1.0` | Normalized end position within the video duration. |
