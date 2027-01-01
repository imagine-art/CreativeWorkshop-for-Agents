# Make a cinemagraph from a short video

A cinemagraph is a still picture in which one part keeps moving: the water of a fountain, steam over a cup, hair in the wind. Film a few seconds with the camera still, then say which part keeps moving.

```sh
bin/cw run video.generate.cinemagraph fountain.mp4 --box "0.3,0.4 0.7,0.9" -o cinemagraph/
```

`box` is two opposite corners, as shares of the picture or in pixels on a full-size thumbnail. Everything outside it is one still frame of the video, taken at `start` unless `at` names another second. The result is a silent MP4 that loops without a visible join when it plays on repeat.

## A part that is not a rectangle

Paint a picture of the same shape as the video, white where it keeps moving and black where it stands still, and pass it as the mask. White paint on a transparent picture works too. The mask replaces `box`.

```sh
bin/cw run video.generate.cinemagraph fountain.mp4 --mask water.png -o cinemagraph/
```

`video.frames.extract` gives you a frame to paint on.

## Choose the loop

- `--style blend` (default) fades the end of the motion into its beginning. It suits water, smoke, clouds and fire. `--overlap` sets how many seconds fade, at most a third of the chosen part; the loop is that much shorter.
- `--style boomerang` plays forward and then backward. It suits hair, leaves, flags and anything that swings. Falling water would climb back up, so use `blend` there.
- `--start` and `--end` choose which seconds of a longer video move. The part may be up to 30 seconds and 1,800 frames.

## Edges and hand-held videos

`--feather` is the width of the soft edge, as a share of the longer side of the picture. Raise it if the edge shows; `0` cuts hard.

`--steady` (on by default) lines every frame up with the still picture, using the things around the moving part. Turn it off for a tripod shot where nearly everything around that part moves too. The tool refuses a video whose camera moves on to another view.

Draw the box or mask wider than the motion, so nothing crosses its edge: what leaves it disappears there. The light should not change during the part you use, or the moving part will differ in brightness from the still picture around it.

For a GIF, pass the result to `video.format.to-animation`. To loop the whole picture, with nothing frozen, use `video.timeline.loop`.
