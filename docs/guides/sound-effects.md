# Make a sound effect from scratch

`audio.synthesize.sound-effect` makes the sounds that edits need most, without a recording or a sample library: whooshes, risers, impacts, sub drops, clicks, swells and reverse cymbals. The output is a stereo WAV.

```bash
echo '{}' > sound.json
bin/cw run audio.synthesize.sound-effect sound.json --kind riser --duration 3 --fade_out 0 -o riser.wav
```

The input is any data file. Only the settings count, its content is not read.

| Kind | Sounds like | Good for |
| --- | --- | --- |
| `whoosh` | air that passes by, loudest just before the middle | camera moves, slides, fast cuts |
| `riser` | noise and a tone that climb to the last moment | the seconds before a reveal |
| `impact` | a hard crack, a falling body and the rumble of a dark room; give it 3 seconds or more, because at 1 second it sounds like a drum | titles that land, hits |
| `sub-drop` | a deep tone that slides down | the moment after an impact |
| `click` | a short tap | buttons, typing, small text |
| `swell` | a soft chord that breathes in and out | logos, calm reveals |
| `reverse-cymbal` | a crash played backwards | the way into a cut |

## Settings

| Setting | Default | What it does |
| --- | --- | --- |
| `kind` | `whoosh` | Which sound to make. |
| `duration` | `1.0` | Length in seconds, 0.05 to 20. |
| `tone` | `0.5` | From deep and dark (0) to high and bright (1). |
| `intensity` | `0.7` | Loudness, from 24 dB down (0) to just under full level (1). The peak never passes -1 dBFS. |
| `stereo_width` | `0.5` | 0 gives both speakers the same sound. |
| `fade_out` | `0.1` | Seconds that the end fades. Use 0 for a riser or reverse cymbal that stops dead on the cut. |
| `sample_rate` | `48000` | 44100 or 48000. |
| `seed` | `1` | Another number gives another take. The same number always gives the same sound. |

For a sound under a video, follow with `video.audio.mix-in`. For plain test tones and noise, use `audio.synthesize.tone`.
