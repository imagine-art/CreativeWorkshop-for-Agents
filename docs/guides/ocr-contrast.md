# Check the contrast of recognized text

Run `bin/cw run image.analyze.text receipt.png -o receipt.json`. Each object in
`lines` includes a numeric `contrast` estimate alongside its text, box and
recognition confidence. A line can have high confidence even when it is faint.

For example, dark letters on white paper can score 21, while solid grey letters
with RGB values of 235 on white can score 1.19. The estimate is the ratio of
the 98th to the 2nd percentile of relative luminance, adding 0.05 to each
before division. It ranges from 1 to 21 and is null if no pixels can be sampled.

The measurement uses the upright line polygon, samples at most 512 × 512
pixels, composites transparency over white and assumes sRGB. It ignores
isolated specks. A textured background can inflate the result and very thin
strokes can disappear from the sampled range. This is a cue for manual review,
not an accessibility assessment or a way to determine whether text is trustworthy.

Contrast never filters text. Plain text and searchable PDF output are unchanged.
