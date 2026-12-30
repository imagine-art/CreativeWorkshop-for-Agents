# Adjust font line-height and tracking metrics

`font.edit.metrics` modifies a font's vertical line-height metrics (ascender, descender, line gap across `hhea` and `OS/2`) and/or applies uniform horizontal tracking across positive-width glyphs in `hmtx`, preserving all glyph outlines.

## Settings

| Setting | Type | Default | Description |
| --- | --- | --- | --- |
| `line_height_scale` | number (0.5–2.5) | `1.0` | Multiplier applied to ascender and descender metrics. |
| `ascender_delta` | integer (-2000–2000) | `0` | Extra font-unit offset added to ascender after scaling. |
| `descender_delta` | integer (-2000–2000) | `0` | Extra font-unit offset added to descender. |
| `line_gap` | integer (-1–2000) | `-1` | Explicit line gap in font units (`-1` keeps existing). |
| `tracking` | integer (-500–1000) | `0` | Uniform letter-spacing added after every glyph that has a width. |
| `use_typo_metrics` | boolean | `true` | Set `OS/2` `USE_TYPO_METRICS` bit for consistent cross-platform line heights. Fonts with an `OS/2` table older than version 2 cannot carry it. |
