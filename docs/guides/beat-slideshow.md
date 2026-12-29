# Turn photos into a video that changes on the beat

Give a few pictures and a song. Each beat brings the next picture, with a short
zoom that settles back, and the video lasts as long as the song.

```sh
bin/cw run audio.analyze.beats song.mp3 -o beats.json
bin/cw run video.timeline.slideshow 1.jpg --extra_images 2.jpg,3.jpg,4.jpg --audio song.mp3 --beats beats.json -o slideshow.mp4
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

The first picture sets the video shape, with a maximum of 3840 pixels on the longer side. The others are scaled and cropped
to fill it. For a phone screen, add `--width 1080 --height 1920`.

- `beats_per_picture`: the pictures change too fast? Use 2 or 4. Fast songs are
  often counted at double speed.
- `first_beat`: the changes land between the strong beats? Try 2.
- `punch`: the zoom at each change. Set 0 for plain cuts.
- `drift`: a slow zoom into each picture. 0.04 is gentle.
- `fit`: `contain` shows each whole picture, with black bars where it does not fit.

Without `--beats`, each picture stays for `seconds` (1 by default). Without
`--audio`, the video has no sound and ends after the last beat or picture.

A tip for a moving effect: make a few versions of one picture that differ in a
single detail, such as a splash that grows, and let them take turns on the beat.
