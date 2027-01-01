# Make a video of a terminal

`video.generate.terminal` shows a terminal session as a video, for a README, a tutorial or a product demo. It runs on your computer, and it
never runs the commands. It only draws what the file says.

## From a text file

```text
$ pip install tidy-photos
Collecting tidy-photos
\e[32mSuccessfully installed tidy-photos-2.1.0\e[0m
@pause 1
$ tidy-photos ~/holiday
Done in 3.4 s.
```

```bash
bin/cw run video.generate.terminal demo.txt --title "tidy-photos" -o demo.mp4
bin/cw run video.format.to-animation demo.mp4 --format gif -o demo.gif
```

- A line that starts with `$ ` is typed, letter by letter. The lines below it are what the command prints.
- `@pause 2` waits two seconds. `@clear` empties the screen.
- Colours are the usual codes, written as `\e[32m`. Text copied from a terminal with its codes works too.
- To print a line that starts with `$ ` or `@pause`, put a backslash before it: `\$ 5 left`.
- `--prompt "PS>"` shows another prompt.

## From a real session

Record it with [asciinema](https://asciinema.org), then make the video:

```bash
asciinema rec demo.cast
bin/cw run video.generate.terminal demo.cast --speed 1.5 --idle 1 -o demo.mp4
```

Recordings of version 1, 2 and 3 work. Waits longer than `idle` seconds are cut, and `waiting_left_out_s` says how much was left out. Editors such
as vim and changes of the window size are shown too. Look at the recording before you share the video: everything that was on the screen is in it.

## Look

- `theme` is `dark`, `light`, `night` or `warm`. `auto` uses the colours of the recording, if it has any.
- `size` is the height of the letters and sets the size of the video. `--window false --margin 0` shows only the terminal.
- Letters that no font has become a box, and `missing_letters` lists them. Give a font that has them as `--font`.

## Limits

- The result is silent and up to 15 minutes long.
- Arabic, Urdu and Hebrew are not joined or turned, as in many terminals.
- Blinking text does not blink, and faint text has its full strength.
