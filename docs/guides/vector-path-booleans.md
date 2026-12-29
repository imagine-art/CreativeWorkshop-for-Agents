# Combine and outline SVG shapes

```bash
bin/cw run vector.path.boolean logo.svg --other cut.svg --operation subtract -o result.svg
bin/cw run vector.path.stroke-to-path icon.svg --width 2 -o outline.svg
```

The result is one path in one colour. Text, clones and embedded pictures are refused: convert them to paths
first. CSS rules in style blocks, clipping and masks are not applied.
