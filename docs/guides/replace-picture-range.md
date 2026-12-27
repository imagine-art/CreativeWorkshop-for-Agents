# Replace a section of picture

A four-second shot has a visual glitch from second 1 to second 2. A corrected
take is ready, but the original dialogue and the timing of the cut must stay.

```sh
bin/cw run video.timeline.replace-range original.mp4 --replacement corrected.mp4 --start 1 --end 2 -o fixed.mp4
```

On Windows use bin\cw.cmd. The first input sets the timeline. Frames with
presentation times at least 1 and strictly below 2 get the replacement.
A selection with no picture is rejected. The first corrected picture lands on the
first selected frame, even when the requested start falls between two frames.
The take then plays at its own speed. Long takes are cut at the selection
boundary. If the take runs out early, the default holds its last frame.
Use `--short reveal` to return to the original instead.

The default center crop fills the frame. Use `--fit contain` for black bars
and the entire take. The output is an SDR, square-pixel H.264 MP4. The
picture is re-encoded throughout, so unaffected regions are not byte-identical.
The first original audio track is kept (AAC copied, other codecs encoded to
AAC). A silent source stays silent. Other tracks and subtitles are omitted.
This operation does not synthesize missing material.
