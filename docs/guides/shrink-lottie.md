# Shrink a Lottie animation

`animation.lottie.optimize` makes a Lottie animation smaller without changing what it shows. It rounds long
decimal numbers, drops the names and metadata that the editor left behind, removes layers and shapes marked as
hidden, removes pictures and scenes that no remaining layer shows, and writes the JSON without spaces.

```sh
bin/cw run animation.lottie.optimize animation.json -o animation-small.json
bin/cw run animation.lottie.optimize animation.lottie --precision 2 -o animation-small.json
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

The result is always Lottie JSON, even when the input is a `.lottie` package. Pictures stored inside the package
are put into the JSON, so the result is one self-contained file. The same input and settings always give the same
file.

The output reports `input_bytes`, `output_bytes`, `saved_bytes`, `saved_percent`, `layers_removed` and
`assets_removed`, so you can see how much was saved.

## Settings

| Setting | Default | What it changes |
| --- | --- | --- |
| `precision` | `3` | Decimal places kept for positions, sizes, colours and curve handles. Whole-number fields such as layer types and indexes are never rounded. |
| `strip_names` | `true` | Remove layer, shape and asset names left by the editor. |
| `strip_metadata` | `true` | Remove editor metadata. |
| `strip_markers` | `false` | Remove named markers. Keep them off if a player jumps to markers by name. |
| `remove_hidden` | `true` | Remove layers and shapes marked as hidden. |
| `recompress_images` | `true` | Save embedded PNG pictures again with stronger lossless compression, keeping every pixel. |

## Limits

- A file that is not valid JSON, or JSON that is not a Lottie animation (no `layers`, `fr`, `ip`, `op`, `w` or `h`), is refused with a message that says what to change.
- Names are removed by default. If the animation uses expressions that look up layers by name, turn `strip_names` off.
- Pictures are only recompressed when they are embedded PNG files. JPEG and WebP pictures are kept as they are.
- Files larger than 50 MB are refused.
