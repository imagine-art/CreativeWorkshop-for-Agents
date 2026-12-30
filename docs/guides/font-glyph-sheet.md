# Generate a font glyph contact sheet

`font.inspect.glyph-sheet` renders encoded glyphs from a font into a crisp, self-contained SVG contact sheet with each glyph's vector outline, Unicode codepoint (`U+XXXX`), and optional PostScript glyph name and vertical metric guides.

## Settings

| Setting | Type | Default | Description |
| --- | --- | --- | --- |
| `columns` | integer (4–32) | `16` | Number of glyph cells per row. |
| `cell_size` | integer (40–160) | `72` | Width and height of each glyph cell in SVG pixels. |
| `unicodes` | string | `""` | Comma-separated Unicode ranges or codepoints (e.g. `U+0020-007E, U+00A0-00FF`); empty renders all encoded glyphs up to `max_glyphs`. |
| `max_glyphs` | integer (1–2048) | `256` | Maximum number of glyphs rendered on the sheet. |
| `theme` | enum | `light` | `light` or `dark` contact-sheet colour theme. |
| `show_names` | boolean | `true` | Show the glyph name at the bottom of each cell. |
| `show_metrics` | boolean | `false` | Draw subtle ascender, baseline, and descender guide lines inside each cell. |
