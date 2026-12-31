# Cut a video at exact frames without compressing all of it again

`video.timeline.smart-cut` keeps the part of a video between two times. Only the frames next to each cut are
compressed again. The rest of the picture is the original data, so it loses no quality and the cut is quick.

```bash
bin/cw run video.timeline.smart-cut talk.mp4 --start 12.4 --end 95 -o part.mp4
```

| Setting | Default | What it does |
| --- | --- | --- |
| `start` | `0` | First moment to keep, in seconds from the beginning of the file. |
| `end` | `0` | Where the kept part stops, in seconds. `0` keeps through the end. |

The result starts with the first frame shown at or after `start`, and ends with the last one before `end`.

## Which tool to use

| You want | Use |
| --- | --- |
| Exact cut, original quality, quick | `video.timeline.smart-cut` |
| A plain H.264 MP4 whatever comes in | `video.timeline.trim` (compresses every frame) |
| To remove a middle section | `video.timeline.cut-out` |

## How it works

A compressed video can only start at a keyframe, and keyframes are often seconds apart. The frames between
`start` and the next keyframe are compressed again, whole groups of frames are copied, and the frames after the
last keyframe before `end` are compressed again.

The result says what happened: `copied_frames` and `reencoded_frames`. Before it is handed over, the tool checks
that the file holds every frame and that both joins decode cleanly to the original pictures.

## When everything is compressed again

The cut is still frame accurate, and a warning says why:

- the two times lie within one group of frames, so there is no whole group to copy
- the codec is not H.264 or HEVC (for example VP9 or AV1)
- the picture is interlaced
- H.264 with open groups or intra refresh, which has no keyframe a copy can safely start from
- the joins did not pass the check

## What is kept

- The exact time of every frame, so variable frame rate stays as it was.
- Rotation, pixel shape and colour description, including HDR in HEVC.
- All readable sound tracks, copied as they are, with their languages. Sound is cut between its own packets, so
  each end can differ by a few hundredths of a second. A track that starts late stays late.
- Text subtitles, shifted to the new start.

## Limits

- MKV and MOV stay MKV and MOV. Everything else comes out as MP4.
- Chapters, cover pictures, picture subtitles (such as those of Blu-ray) and data tracks are left out.
- HEVC that mixes copied and new frames is tagged `hev1`. Some Apple players only open `hvc1`.
- Dolby Vision data is not kept. Profile 5 is refused, because its colours would be wrong without it.
- While it runs it needs free disk space of a few times the size of the part you keep.
