# Put a sound around the listener

`audio.effects.spatial` makes sound for headphones that seems to come from a place around the head. This is also called binaural, 3D or 8D
audio. Everything runs on your computer.

```bash
bin/cw run audio.effects.spatial song.mp3 -o around.wav                                    # goes round once in 10 seconds
bin/cw run audio.effects.spatial bee.wav --turn_seconds 4 --height 20 --distance 0.5 -o bee-3d.wav
bin/cw run audio.effects.spatial voice.wav --motion still --angle -90 -o voice-left.wav
bin/cw run audio.effects.spatial film-5.1.wav --motion still -o film-headphones.wav        # loudspeakers all around you
```

To say where the sound is at which time, write a text file and give it as `--path`:

```text
0:00 front, 3 m
0:05 left, up 30, 1 m
0:08 behind
0:12 120
```

- **Places:** `front`, `front right`, `right`, `back right`, `behind`, `back left`, `left`, `front left`, `above`, or degrees clockwise from the
  front. Add `up 30` or `down 20`, and a distance such as `2 m`. What a line does not say stays as it was.
- **Between two times** the sound moves the shorter way round. From the front to behind it goes past the right ear.
- **Stereo:** the left and right side stand `spread` degrees apart and move together.
- **Surround sound:** each channel of a file up to 7.1 gets the place of its loudspeaker.
- **Loudness:** the result is as loud as the input. When its peaks would not fit into the file it is turned down, and `turned_down_db` says how much.

## How it works

Each direction has its own small delay between the ears and its own filter for each ear. They come from the measurements of the KEMAR dummy head
by Bill Gardner and Keith Martin at the MIT Media Lab (1995).

## Limits

- It is for headphones. On loudspeakers the effect is lost.
- The ears are those of a dummy head. Yours are different, so front and behind can be hard to tell apart, above all for a sound that stands still.
- The measurements end 40 degrees below the ears.
- The result is a stereo WAV with 48 kHz, or 44.1 kHz when the input has that. Change it with `audio.format.convert`.
- A sound can be up to 20 minutes long. A stereo song takes about as long as a quarter of its length.
