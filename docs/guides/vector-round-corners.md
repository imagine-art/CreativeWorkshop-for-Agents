# Round the corners of SVG shapes

`vector.path.round-corners` softens the corners of icons, logos and letters that were turned into paths. It is also the usual step before cutting vinyl or routing wood, where sharp points lift or break.

```bash
bin/cw run vector.path.round-corners logo.svg --radius 6 -o soft.svg
```

## Settings

| Setting | Default | What it does |
| --- | --- | --- |
| `radius` | `4` | Radius in the units of the drawing, which are those of its `viewBox`. |
| `min_angle` | `5` | A corner where the line turns by this many degrees or less stays. Raise it to 30 or so to keep curves that were drawn as many short lines. |
| `style` | `round` | `chamfer` cuts the corner off straight. `radius` is then how far from the corner the cut begins. |

## What changes and what does not

- Only a corner between two straight lines is rounded. Curves, and corners where a line meets a curve, stay as they are.
- Two corners share the side between them. When it is too short, each one gets at most half of it.
- Outside and inside corners, holes, open lines, rectangles and polygons all work. A rectangle that has round corners already is left alone.
- The radius looks the same inside a scaled group. A group that is stretched in one direction stretches its corners too.
- Clip paths, masks, patterns and arrow heads are left alone, and so is text. Turn text into paths first.
- A polygon with round corners becomes a path. A shape that has to stay a polygon, because a style sheet says so, is left alone and named in the warnings.
- Colours, ids, groups, comments and unchanged paths are kept.
