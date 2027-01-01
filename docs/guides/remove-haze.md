# Take haze out of a photo

Haze, fog and smog lay the colour of the air over a photo. The farther away something is, the paler and flatter it
looks. `image.restore.dehaze` works out how much air lies in front of each place and takes it away, so distant
hills, skylines and colours come back.

```sh
bin/cw run image.restore.dehaze valley.jpg -o clear.png
bin/cw run image.restore.dehaze skyline.jpg --strength 1 -o clear.png
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

| Setting | Default | What it changes |
| --- | --- | --- |
| `strength` | `0.8` | How much of the haze goes. `1` removes all of it, which can look harsh. Lower values keep some of the depth that haze gives a view. |
| `brighten` | `true` | Gives back most of the brightness that goes with the haze, so the photo does not turn dark. Black and white stay where they are. |

The result reports `haze`: the share of the light in the photo that came from the air and not from the scene, in
percent. A clear photo has a few percent and comes back almost unchanged, with a note that says so.

## What to expect

- Things nearby hardly change. The change grows with distance, as the haze does.
- Sky and thick fog have the colour of the air itself. They stay soft, because nothing lies behind them to bring
  back.
- A large white or pale grey thing close to the camera, such as a white wall or snow, can be taken for haze and
  turn a little darker. Lower `strength` for such photos.
- Transparency, the colour profile and the print size stay. The result is an 8-bit PNG.
- Only what shows is measured. A cutout gives the same haze and the same pixels with or without clear room around it.
- It also helps photos taken through a dusty window, and gives flat aerial and drone photos more depth.
