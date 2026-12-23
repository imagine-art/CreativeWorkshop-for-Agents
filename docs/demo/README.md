# Make three social clips and a cover

[Watch the 21-second demo with sound](../assets/demo.mp4). It shows one CreativeWorkshop run, then plays the results with the original countdown. The recording skips processing time. The exports play at their original speed.

From the root of this checkout, run

```sh
bin/cw run docs/demo/launch.yaml docs/demo/launch.mp4 -o out/
```

On Windows, replace `bin/cw` with `bin\cw.cmd`. The first run downloads the tools it needs. The clip stays on your machine.

| File in `out/` | What to look for |
| --- | --- |
| `launch.reel.mp4` | The rocket stays in the center of the 720 × 1280 crop. |
| `launch.square.mp4` | The 960 × 960 cut leaves more of the launch pad in view. |
| `launch.audiogram.mp4` | The waveform follows the countdown over a still from the launch. |
| `launch.cover.png` | The vertical frame at 7.1 seconds, before captions are added. |

The [recipe](launch.yaml) levels the audio to a target of -16 LUFS, fades the ends and reuses that mix in all three clips. It highlights each word using the hand-timed captions in [launch.srt](launch.srt). This example needs no speech model.

To transcribe your own recording, use the [video post kit](../../recipes/video/social/post-kit.yaml) or the [audio post kit](../../recipes/audio/social/post-kit.yaml). Those recipes generate their own captions and produce a different set of files.

## Credits

[Artemis I Launch Collage](https://images.nasa.gov/details/A1Launch) and [Artemis I Launch Imagery](https://images.nasa.gov/details/KSC-20221116-MH-WEL01-0001-Artemis_I_Launch_Imagery-3319254) courtesy of NASA. The [13.6-second input](launch.mp4) combines edited launch views and the countdown from the first recording. NASA does not endorse this project.

The demo introduction uses excerpts from [One Cool Minute](https://loyaltyfreakmusic.com/music/minimal-ambient-bounce/) and [After Party](https://loyaltyfreakmusic.com/music/robot-dance/) by Loyalty Freak Music, released under [CC0](https://creativecommons.org/publicdomain/zero/1.0/).
