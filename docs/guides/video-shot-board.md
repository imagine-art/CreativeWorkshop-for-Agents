# Make a storyboard sheet from a finished video

`video.frames.shot-board` finds the shots of a video, picks the sharpest of several frames from the middle of each one, and lays them out as one sheet. Under every picture stand the shot number, the start time and the length. Use it to review an edit, to plan a reshoot, or to show an AI film to a client at a glance.

```bash
bin/cw run video.frames.shot-board film.mp4 --columns 5 -o film-board.zip
```

The ZIP holds `shot-board.png` and `shots.json`. The data lists `shot`, `start`, `end`, `duration`, `timecode` and `frame_time` (the moment the picture was taken from), all in seconds from the first picture.

## Settings

| Setting | Default | What it does |
| --- | --- | --- |
| `threshold` | `10` | How large a change starts a new shot, the same as in `video.analyze.detect-scenes`. Lower finds more. |
| `min_shot` | `0.4` | Seconds. A shorter shot joins the one next to it. |
| `columns` | `4` | Pictures next to each other, 1 to 8. |
| `tile_width` | `320` | Width of each picture in pixels. |
| `labels` | `true` | Number, start time and length under each picture. |
| `max_shots` | `60` | Most shots on the sheet. The longest ones are kept, with their own numbers. |
| `sample_per_shot` | `5` | Frames to compare in each shot. More takes longer and avoids more motion blur. |

`video.frames.contact-sheet` takes frames at even times instead, whatever happens in the video. Slow dissolves have no clear cut, so both sides of one can count as a single shot.
