# Turn a storyboard into an animatic

An animatic is a rough film made of drawings. It shows how long each shot lasts
and whether the dialogue fits, before anything is filmed, animated or generated.

Write the shots in `shots.json`, in order:

```json
{"shots": [
  {"id": "1A", "seconds": 3, "picture": "harbour.png", "move": "push-in",
   "speaker": "Mara", "dialogue": "We leave at dawn.", "dialogue_at": 0.5},
  {"id": "1B", "seconds": 2.5, "picture": "boat.png", "move": "pan-right", "transition": "dissolve"},
  {"id": "2", "seconds": 2, "note": "Wide: the open sea"}
]}
```

Put the drawings in a ZIP, then run:

```sh
bin/cw run video.generate.animatic shots.json --pictures board.zip --music song.mp3 -o animatic.mp4
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

You get the film, the dialogue as subtitles, and a list with the first and last
frame of every shot for the editor. A shot without a picture becomes a grey card
with its `note`.

## What a shot can have

- `seconds` or `frames`: how long it lasts. This is the only thing a shot needs.
- `move`: `hold`, `push-in`, `pull-out`, `pan-left`, `pan-right`, `tilt-up` or
  `tilt-down`. `amount` is how far: 0.2 is gentle, 1 is strong.
- `from` and `to`: your own move, instead of `move`. Each is `[across, down, closeness]`.
  `[0.5, 0.5, 1]` is the whole picture, and `[0.3, 0.4, 2]` is a view half as
  wide, around a point left of the middle.
- `ease`: `smooth` starts and stops gently, `even` keeps one speed.
- `transition`: how the shot begins. `cut`, `dissolve` from the shot before, or
  `black`, which fades out to black and in again. `transition_seconds` is 0.5 by default.
- `voice`: a sound file in the same ZIP. It starts at `dialogue_at`.

## When a line is too long

The work stops and names the shot, such as `shot 4 needs about 3.0 s and has 1.0 s`.
A line without a `voice` file is an estimate from `words_per_minute` (160 by
default), so read it aloud before you change a scene for it. With a `voice` file the
recording itself is measured. `--long_dialogue run-on` lets a line continue over the next shot.

## Settings

- `aspect`: `9:16` for a phone, `2.39:1` for a wide cinema picture.
- `burn_in`: what is written on the picture. `shot,timecode` leaves out the
  dialogue, and an empty value leaves the picture clean.
- `fit`: `cover` fills the frame with each drawing and crops its edges.
- `missing_picture`: `card` makes the film although some drawings are not ready.
- `fps`: 24 by default. The timecode counts every frame and drops none, at 29.97 too.

A dissolve does not change the timing: the new shot begins on its own frame, and
the last picture of the shot before fades away over it. The last picture of a
shot holds still while it fades.
