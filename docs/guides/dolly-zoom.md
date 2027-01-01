# Zoom the background of a shot

Use a continuous SDR shot with a near subject and background at visibly different distances. The effect gradually enlarges the background behind the near subject. The setting `amount` is the final enlargement. A value of `0.12` means 12 percent.

```bash
bin/cw add transformers
bin/cw run video.effects.dolly-zoom shot.mp4 -o zoom.mp4 --amount 0.12 --subject 0.25,0.10,0.67,0.95
```

The optional `subject` box gives the left, top, right and bottom edges as fractions of the frame. Include background within the box and leave some visible outside it. Use a box that encloses the same subject for the full shot. With no box, the effect uses a depth threshold to choose the foreground.

The shot can be up to 10 seconds long and 1920 pixels on its longest side. For the best edges, use a stable, well-separated subject. Areas hidden by the subject are filled from nearby background pixels and can look soft or show artifacts in detailed scenes. Trim the video to one shot first. A sudden large change stops the run, but this is only a safeguard: a cut between two shots of similar brightness can pass unnoticed. Strong movement, overlapping depth layers, and large reveals can cause a refusal. The MP4 uses a constant frame rate and includes the first audio track when present.

The conformance fixture `dolly-zoom.mp4` is the first half-second of the repository's existing `passer-by.mp4` fixture, sampled at 6 fps and scaled to 320 pixels wide.
