# Shatter a logo or a 3D model

`3d.animate.shatter` breaks a 3D model into solid pieces and lets them move like real ones: they fly, turn, bump into each other, land and roll to rest. Played backwards, they fly together and form your logo.

![The Creative Workshop logo in four panels: it bursts with glowing edges, falls and breaks on the ground, crumbles from the top, and blows away in the wind. Each time the pieces fly back together.](shatter-a-logo/styles.webp)

```sh
bin/cw run vector.convert.mesh conformance/fixtures/vector/mark.svg --depth 10 --step 2 -o logo.glb
bin/cw run 3d.animate.shatter logo.glb -o shattered.glb
bin/cw run 3d.animate.shatter logo.glb --play together --style wind --pieces 150 --hold 1 -o reveal.glb
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

The result is a GLB with one animation, which plays in browsers, game engines and 3D programs. Drop it into any online glTF viewer to watch it. To put it on a page, use Google's `<model-viewer>`:

```html
<script type="module" src="https://ajax.googleapis.com/ajax/libs/model-viewer/4.0.0/model-viewer.min.js"></script>
<model-viewer src="reveal.glb" autoplay camera-controls style="width: 100%; height: 480px"></model-viewer>
```

## Choose the effect

| Setting | What it does |
|---|---|
| `--style burst` | the model explodes from the middle |
| `--style drop` | it falls in one piece and breaks on the ground |
| `--style crumble` | it comes apart from the top down |
| `--style wind` | the pieces blow away to the right |
| `--play together` | the same backwards, so that the pieces form the model |
| `--play loop` | apart and together again, and it repeats without a jump |
| `--gravity 0` | the pieces float in space |

Other settings worth trying:

- `--pieces 200` for fine rubble, `--pieces 12` for big chunks. Parts that stand apart in the model also move on their own, so a word made of ten letters has at least ten pieces.
- `--edges clean` cuts flat sides like those of a crystal. The normal `rough` ones look like broken stone.
- `--inside "#8b5cff" --glow 0.5` gives the broken faces a colour and lets them shine. Without it they continue the colour next to them, as if it went all the way through.
- `--speed 1` is real speed, the normal `0.5` is slow motion. `--seconds` is the length of the whole animation, and `--hold` the part of it in which the model stands whole.
- `--seed 2` breaks it in another way. The same seed always gives the same pieces.

## What to expect

While it stands whole, the model looks as it did before, with its pictures, colours, size and place. Every piece is a closed solid, and together they have the volume of the model, so a single frame can also be used as a model of rubble.

- **The physics works at one size.** Every model moves as if it were two metres long, so a ring and a house break in the same way. Use `--speed` to make something look larger (slower) or smaller (faster).
- **Surfaces without a thickness get a thin one**, like the shell of an egg. Holes up to a twentieth of the size of the model are closed.
- **Glass shows its cracks from the start**, because the pieces are already there while the model stands whole.
- **Where parts run through each other**, the smaller one keeps the place. Otherwise two pieces would fill the same spot and flicker.
- **Bones and earlier movements are left out.** The model breaks in the pose in which it stands in the file.
- **A model on its side** comes from a file with another axis up. Use `--up z` or `--up y`.
- **Time and size.** A logo takes a few seconds, 500 pieces about half a minute. A model may have up to a million faces. Make a larger one lighter with `3d.mesh.decimate` first.
