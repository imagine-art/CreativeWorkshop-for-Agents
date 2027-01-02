# Follow the picture with sound

`video.audio.follow-picture` moves a clip's sound left and right as its source moves on screen. The two sides stay in phase, so mono playback does not go hollow. Total power stays steady.

```sh
bin/cw run video.audio.follow-picture talk.mp4 --follow face -o followed/
bin/cw run video.audio.follow-picture clip.mp4 --follow box --box 0.1,0.2,0.3,0.4 -o followed/
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

## Settings

- `follow` is face or box
- `box` is drawn around the subject on the first frame, and the subject is then found again on each later frame. With `face`, it picks the person when several are visible
- `width` is how far the sound may travel
- `distance` makes the sound quieter
- `smooth` slows a sudden move
- `off_screen` holds the last side
- `sound` follows the picture or stays centred

## Limits

- The video must already have sound.
- A face the detector misses cannot be followed.
- A subject that turns or changes its look a lot can be lost. The clip is then refused, with the time where it was lost, instead of moving the sound to the wrong place.
- A subject hidden for under a second keeps its last side.
