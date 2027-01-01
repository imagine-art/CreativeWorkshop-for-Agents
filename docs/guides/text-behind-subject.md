# Put a title behind a person

From the repository root on Windows, try this example.

```bat
bin\cw.cmd run video.effects.text-behind-subject conformance/fixtures/video/face.mp4 -o ../text-behind-demo/checked/
```

Before, a portrait moved across a plain background for 3 seconds. After, the word
TITLE stayed in the centre as the portrait crossed it. The person covered 25.7%
of the letters on average and 59.0% at most. Open `face.video.mp4` to see the
result and `face.report.json` for the measurements and warnings.

- Set `--text` to one or more lines. The included fonts cover Latin, Persian
  and Hindi. Supply `--font` for a different outline font. It must cover the whole title.
- `--size` is letter height in percent of picture height. `--color` takes hex
  like `"#FFEB60"`. Use `--position` for the centre, an edge or a corner such as
  `top-left`. Adjust `--edge_softness` in pixels around the person.
- Set `--start` and `--end` in seconds. Zero for the end means the whole
  remaining clip. Choose `none`, `fade` or `rise` for `--enter`.
- The first frame in that interval anchors the title. Pan, rotation and zoom
  can carry it off screen. Use `--follow_camera false` to hold it on screen.

Use a single shot with a visible person during the title. Damaged videos,
videos over five minutes, invalid times, empty or oversized titles and missing
letters stop the run. So do HDR videos, detected cuts and background motion that
cannot be tracked. Firelight, exposure changes and moving things in the
background are fine while part of the scenery stays in view. A nearly unchanged plain wall counts as still. A picture or poster that slides across a plain wall
cannot be told from a moving camera. Cuts between similar
scenes, reflections, fine hair and objects at different depths can fool the
detectors. Check the result. The reported pixel error measures agreement among
tracked points, not actual drift. A null share means no fit was measured.

The MP4 keeps frame times and the first sound track. Non-AAC sound is converted
to AAC. On an Intel Core i5-10300H running Windows, a 1920 × 1080 clip of 48
frames took 25.7 seconds, about two frames per second.
