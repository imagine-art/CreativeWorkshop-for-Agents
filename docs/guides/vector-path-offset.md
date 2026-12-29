# Offset SVG vector paths

`vector.path.offset` grows (outsets) or shrinks (insets) SVG vector paths by a signed distance in SVG user units using `usvg` path flattening and Shapely polygon offsetting. Useful for sticker die-cut bleed contours, laser-cutter kerf compensation, boldening icons, and nested outline artwork.

## Settings

| Setting | Type | Default | Description |
| --- | --- | --- | --- |
| `distance` | number (-500 to 500) | `4.0` | Signed offset distance in SVG user units (positive grows paths, negative shrinks paths). |
| `join` | enum | `round` | Corner join style: `round`, `miter`, or `bevel`. |
| `miter_limit` | number (1 to 50) | `4.0` | Maximum miter ratio before beveling sharp corners when `join` is `miter`. |
| `merge` | boolean | `false` | Union all offset shapes into a single silhouette path. |
| `keep_original` | boolean | `false` | Keep the original shapes layered above the offset paths. |
| `expand_viewbox` | boolean | `true` | Expand the SVG `viewBox` when a positive outset extends past the original canvas. |
