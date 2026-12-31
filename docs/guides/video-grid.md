# Play several videos in a grid

`video.composite.grid` puts two to nine videos in one picture, all playing at the same time. Use it to compare takes or AI models, to show many clips at once, or for a video wall. Clips of any size, shape and frame rate can go together.

```bash
bin/cw run video.composite.grid model-a.mp4 --extra_videos "model-b.mp4,model-c.mp4,model-d.mp4" \
  --labels "Model A,Model B,Model C,Model D" -o wall.mp4
```

The input is the first video, and `extra_videos` follow in reading order.

## Settings

| Setting | Default | What it does |
| --- | --- | --- |
| `extra_videos` | empty | Paths to the other videos with commas between them. Empty shows the input twice. |
| `columns` | `2` | Videos next to each other, 1 to 3. The rows follow from the number of videos. |
| `cell_width`, `cell_aspect` | `640`, `16:9` | Size and shape of each video. Shapes: `16:9`, `9:16`, `1:1`, `4:5`. |
| `fit` | `cover` | `cover` fills the cell and crops the rest. `contain` shows the whole picture with bars. |
| `gap`, `background` | `8`, `black` | Space between the videos, and the colour of gaps, bars and empty cells. |
| `labels` | empty | Names with commas between them. `"Before,,After"` leaves the second one without. |
| `audio` | `first` | `first` plays the sound of one video, `mix` of all of them, `none` nothing. |
| `audio_cell` | `1` | Which video is heard with `audio: first`. |
| `short_clips` | `hold` | A shorter video stays on its last picture, or starts again with `loop`. |
| `length` | `longest` | Stop with the `longest` or the `shortest` video. |

For two videos in their own size, `video.composite.stack` is enough. For a wipe between two versions of one shot, use `video.composite.before-after`.
