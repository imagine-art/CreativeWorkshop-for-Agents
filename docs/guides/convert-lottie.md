# Convert a Lottie animation

`animation.lottie.convert` turns Lottie JSON into a `.lottie` package and back, or into a Telegram animated sticker.

```sh
bin/cw run animation.lottie.convert hero.json -o hero.lottie
bin/cw run animation.lottie.convert hero.lottie -o hero.json
bin/cw run animation.lottie.convert hero.json -o hero.tgs
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`. The ending of the output name picks the format.

- **lottie**: one compressed file, with the pictures stored beside the animation. A package given as input is copied whole.
- **json**: plain Lottie, with the pictures embedded. If a package holds more than its first animation, a warning says what was left out.
- **tgs**: a Telegram sticker.

Between `lottie` and `json` nothing in the animation changes, including parts that only some players know.

## Stickers

The animation is fitted into 512 by 512 pixels and counted at 60 frames a second, at the same speed as before.
It is refused, with the reason, if it is longer than 3 seconds, larger than 64 KB, or uses something
[Telegram does not accept](https://core.telegram.org/stickers), such as text, pictures, masks, effects or expressions.
Two things are not checked: that the animation loops, and that nothing leaves the canvas.
