# Animate a 2D character rig to Lottie

Export a rigged 2D character (`.rig` from `animation.rig-2d.from-layers` or `animation.rig-2d.find-joints`) directly into an editable Lottie animation (`.json` or `.lottie`), with parented null-bone layers, joint pivots, and embedded PNG parts.

## Quick start

```bash
# Idle breathing animation as standalone Lottie JSON
bin/cw run animation.rig-2d.lottie character.rig -o hero-idle.json

# Walk cycle as a compressed dotLottie package with extra margin
bin/cw run animation.rig-2d.lottie character.rig --preset walk --format lottie --padding 64 -o hero-walk.lottie

# Wave animation, then render PNG frames for preview
bin/cw run animation.rig-2d.lottie character.rig --preset wave --duration 2.5 -o hero-wave.json
bin/cw run animation.render.frames hero-wave.json -o preview-frames.zip
```

## Custom keyframes

A bone’s opacity scales the original opacity of each picture attached directly to it. Child bones keep their own opacity.

Pass a JSON file via `--motion` to animate specific bones with `rotation` (degrees), `position` (delta `[dx, dy]` from rest pose), `scale` (`[sx, sy]` percent), and `opacity` (`0..100`). Keyframes accept `t` (seconds) or `frame`, plus named easing (`linear`, `ease-in`, `ease-out`, `ease-in-out`, `bounce`, `hold`) or a 4-number cubic bezier `[ox, oy, ix, iy]`:

```json
{
  "fps": 24,
  "duration": 2.0,
  "bones": {
    "arm_r": {
      "rotation": [{"t": 0, "v": 0}, {"t": 0.6, "v": 120, "easing": "ease-out"}, {"t": 2.0, "v": 0}]
    }
  }
}
```

## Notes and limitations

- Every bone becomes a Lottie null layer (`ty: 3`) positioned at its joint pivot, and each art layer (`ty: 2`) is parented to its bone so you can tweak timing or poses in any Lottie editor.
- Built-in presets (`idle`, `walk`, `wave`, `jump`, `bounce`, `none`) target standard humanoid bone names and fall back to a generic hierarchical sway for custom rigs.
- Rig deformation is rigid-body per part (no mesh warping or IK solver baked into Lottie expressions).
