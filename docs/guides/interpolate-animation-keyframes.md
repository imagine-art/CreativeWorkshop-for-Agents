# Interpolate 2D Animation Keyframes

Generate smooth in-between drawings from two or more 2D keyframe images in a ZIP archive, with easing curves, an MP4 preview, and a JSON quality report.

## Commands

```sh
# Generate 3 linear in-betweens between each pair of key drawings
bin/cw run animation.keyframe.interpolate keyframes.zip -o out/

# Smooth ease-in-out timing with higher accuracy for fine line art
bin/cw run animation.keyframe.interpolate keyframes.zip --inbetweens 4 --easing ease-in-out --quality accurate --fps 24 -o smooth/

# Seamless loop with a custom cubic Bezier timing curve
bin/cw run animation.keyframe.interpolate keyframes.zip --inbetweens 3 --easing custom --custom-bezier "0.2,0,0.2,1" --loop -o loop/

# Output only the generated in-between frames (omit original keys)
bin/cw run animation.keyframe.interpolate keyframes.zip --include-keys false -o inbetweens-only/
```

## Outputs

- `frames.zip`: numbered 8-bit PNG sequence (`frame_0001.png` onward) preserving RGBA transparency when present, plus `report.json`.
- `report.json`: per-frame timestamps, eased timing fractions, per-pair motion displacement, bidirectional flow confidence, and warnings.
- `preview.mp4`: playable H.264 preview of the complete sequence at the requested frame rate.

## Limitations

- All key drawings in the archive must share the same pixel dimensions (align mixed-size frames first with `animation.frames.align`).
- Output PNGs are always written at 8 bits per channel (including key frames when `--include-keys` is enabled); 16-bit inputs are down-converted to 8-bit.
- Minimum frame size is 8x8 pixels; maximum is 4096px per side (16M pixels), up to 200 keyframes and 2000 output frames.
- Very large pose changes or appearing/disappearing limbs lower flow confidence; when the report warns about large motion, add a breakdown key drawing between those two keys.
