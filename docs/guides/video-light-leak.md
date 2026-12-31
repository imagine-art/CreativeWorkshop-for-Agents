# Add film light leaks to a video

`video.effects.light-leak` adds the light that gets into an old film camera: soft coloured bands that drift in from an edge, tremble a little and fade. The light does not depend on what is in the shot. It is laid over the picture the way light adds up on film, so dark parts take on colour and bright parts never turn darker.

```bash
bin/cw run video.effects.light-leak clip.mp4 --style red-orange --strength 0.7 --side right -o leak.mp4
```

Size, length, frame times, sound and subtitles stay as they are. The result lists when the first ten leaks come and from which side.

## Settings

| Setting | Default | What it does |
| --- | --- | --- |
| `style` | `amber` | `amber`, `red-orange`, `blue-violet` or `rainbow`. |
| `strength` | `0.5` | How bright the light gets, 0 to 1. |
| `frequency` | `0.3` | Leaks per second. 0.3 is about one every three seconds, 1 or more flickers like the end of a reel. |
| `side` | `random` | Edge that the light comes from. |
| `softness` | `0.6` | From bands with a clear edge (0) to a wide glow (1). |
| `seed` | `1` | Another number gives other leaks. The same number always gives the same ones. |

Every video gets at least one leak, however short it is. For flares around the lamps in the picture itself, use `video.effects.lens-look`.
