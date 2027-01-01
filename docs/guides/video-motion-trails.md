# Add motion trails to a video

`video.effects.motion-trails` creates decaying motion-echo ghost trails, bright `lighten`/`screen` light trails, or `rgb-split` chromatic time-echo trails across a video while preserving the original audio track.

## Settings

| Setting | Type | Default | Description |
| --- | --- | --- | --- |
| `mode` | enum | `echo` | `echo` (exponential decay), `lighten`, `screen`, or `rgb-split`. |
| `decay` | number (0.1–0.95) | `0.72` | Strength kept by each older echo in `echo`, `lighten`, and `screen`. |
| `trails` | integer (2–16) | `6` | Number of past frames that leave an echo in `echo`, `lighten`, and `screen`. |
| `stride` | integer (1–10) | `2` | Frame gap between echoes, or between colour channels in `rgb-split`. |
| `strength` | number (0.1–1.0) | `0.85` | Blend factor between original video and trailed output. |
