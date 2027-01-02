# Cut a wide talk into shots

`video.timeline.virtual-multicam` turns one wide recording into wide, medium and close shots. It cuts toward the face whose mouth is moving.

```sh
bin/cw run video.timeline.virtual-multicam talk.mp4 -o shots/
bin/cw run video.timeline.virtual-multicam talk.mp4 --aspect 9:16 --minimum_shot 1.5 -o shots/
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

## Settings

- `aspect` is the picture shape, such as `16:9` or `9:16`.
- `shots` names the kinds to use: wide, medium and close.
- `minimum_shot` is the shortest shot, in seconds.
- `pace` is slow, medium or fast. Slow holds each shot 1.6 times `minimum_shot`, medium 1.25 times, and fast exactly that long.
- `follow` cuts to the moving mouth when it is true.
- `maximum_zoom` limits a close shot.

The output folder holds `video.mp4` and `shots.json`. The source must be at least 160 by 90, with one to four faces.

## Limits

- It looks for the moving mouth, not for a voice. Chewing, laughing or a hand over the mouth can fool it, and so can a speaker who faces away.
- Each shot holds still. A person who walks gets a wider shot, not a camera move.
- A close shot of a small face is enlarged, so record the wide shot as large as you can.
