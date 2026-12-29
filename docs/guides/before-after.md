# Show a before and after

```sh
bin/cw run image.effects.before-after old.jpg --after new.jpg -o compare.mp4
bin/cw run video.composite.before-after raw.mp4 --after graded.mp4 -o compare.mp4
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

A line glides over the picture. On its left is the first version, on its right
the second. Use it for a retouched photo, a colour grade, an upscaled clip or a
restored recording.

- `movement` is `back-and-forth`, `once` for a single reveal, or `middle` for a
  line that stands still.
- `direction down` moves the line up and down, which suits upright video.
- `sweep` and `hold` set the pace in seconds. For pictures, one full round makes
  a clip that repeats without a jump.
- `before_label` and `after_label` change the words, for example to `720p` and
  `4K`. Leave them empty for none.

The bigger version sets the size of the result, up to `largest_side`, so the
gain of an upscaled picture stays visible. A version in another shape is cropped
around its centre, and the result then says `cropped`. See-through parts of a
picture are shown on white.

Two videos start together and end with the shorter one. If one of them starts
later, trim it first. You hear the second version; `sound` changes that.
