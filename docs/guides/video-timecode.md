# Burn timecode into a review copy

`video.composite.timecode` writes a running timecode into a video, so that a note such as "cut at 01:02:13:07" means one exact frame to everybody. It can add the frame number, the name of the clip or version, and the guides that show what is safe from cropping.

```bash
bin/cw run video.composite.timecode edit-v3.mp4 --start 01:00:00:00 --label "Teaser v3" --show_frames true --guides safe-areas -o review.mp4
```

Each picture gets the number that belongs to its time, also in phone footage with uneven frame times. All sound tracks and subtitles stay. The result reports `first_timecode` and `last_timecode`.

## Settings

| Setting | Default | What it does |
| --- | --- | --- |
| `start` | `00:00:00:00` | Timecode of the first picture. Many edits start at `01:00:00:00`. |
| `drop_frame` | `false` | For 29.97 and 59.94 frames a second only. See below. A `;` before the frames in `start` asks for it too. |
| `show_frames` | `false` | The frame number under the timecode. The first picture is 0. |
| `label` | empty | One line above the timecode. |
| `position` | `bottom-left` | `top-left`, `top-right`, `bottom-left` or `bottom-right`. |
| `size` | `0.05` | Height of the digits as a share of the picture height, 0.02 to 0.2. |
| `color`, `box`, `box_color` | `white`, `true`, `black@0.6` | Text colour, and the box behind it. |
| `guides` | `none` | `safe-areas` draws the action-safe (90%, white) and title-safe (80%, yellow) frames, `center` a cross, `both` all of them. |

## Drop-frame

Video at 29.97 frames a second is a little slower than its numbers, which run to 30. After an hour the timecode is 3.6 seconds behind the clock. Drop-frame timecode catches up by leaving out the numbers 00 and 01 at the start of every minute, except every tenth: `00:00:59;29` is followed by `00:01:00;02`. No picture is lost, only numbers. Use the same choice as the edit the notes are for.
