# Measure picture motion between two cuts

```sh
bin/cw run video.analyze.global-motion conformance/fixtures/video/sign.mp4 --rate 8 -o motion.json
```

On Windows use bin\cw.cmd. Increase the sample rate for quick movement.
A sample is the first available picture at or after a target time. Times
are relative to the first picture. If the decoder clock stops advancing,
the report flags estimated timing and uses the frame rate as a fallback.

Each interval describes how points on the **picture** moved from the first
sample to the next. A stationary subject moving left in the frame can be a
camera pan to the right. This tool cannot recover a physical camera path.

- `dx` and `dy` are the displacement of the picture center as fractions of
  width and height. Positive means right and down. Multiply by display size
  to get pixels. On a 1920-wide frame, 0.01 means about 19 pixels right.
- `clockwise_degrees` is the rotation, and `scale` is the size ratio.
  A value of 1.02 means a 2% increase between these samples.
- `inliers` counts points supporting the fit among `tracks` that survived
  tracking in both directions. `coverage` is the fraction of picture area
  spanned by the supporting points. None of these is a probability.
- `unknown` replaces the transform when evidence is weak. Do not treat
  these intervals as still or integrate motion across a gap.

Only two sampled grayscale pictures are compared at a time, at most 768
pixels on the long side. A single translation, rotation and uniform scale
cannot represent parallax or large perspective changes. A moving foreground
can dominate the fit. Check the original before treating a change as a cut.
