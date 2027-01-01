# Match a voice line to a room

A line recorded in a studio, or made by a dubbing tool, stands out in a scene filmed on location: it has no echo, it is
too close, and there is no background behind it. `audio.mix.match-room` listens to someone speaking in the scene and
makes the clean line sound as if it was recorded there.

```bash
bin/cw run audio.mix.match-room line.wav --reference scene.mp4 -o matched/
bin/cw run audio.mix.match-room line.wav --reference scene.mp4 --reference-start 42 --reference-length 20 -o matched/
bin/cw run audio.mix.match-room line.wav --reference scene.mp4 --distance 2 --room-noise 0 -o further-away/
```

The folder holds the line as a WAV file and a report of what was measured.

- **Echo** is measured where the speaker stops and the room rings on. `--echo 0.5` makes it half as long, `0` leaves it
  out.
- **Distance** is how much of the sound is echo. `--distance 2` moves the microphone twice as far away.
- **Tone** follows the recording in broad strokes. The voices themselves differ too, so `--tone 0.5` is a good choice
  when a deep voice is matched to a high one.
- **Background noise** is made new from the quietest moments of the recording. Use `--room-noise 0` when the scene's
  own background keeps running under the line.

The echo rings on after the last word, so the result is a little longer than the line. `--ring-out false` keeps the
exact length.

## What it needs

At least 3 seconds of speech from the room, better 10 to 20, with a few pauses and without music. The line should be
clean: echo already in it stays and the room is added on top. Use `audio.restore.dereverb` on it first if needed.

It stops and says why when the recording holds music, is silent, or has no pauses to listen to.

## How exact it is

Measured in simulated rooms with four pairs of voices:

| Echo in the room | Echo found |
|---|---|
| none to hear (0.1 s) | none added |
| 0.3 s, a small office | 0.3 to 0.6 s, sometimes none |
| 0.5 to 0.6 s, a living room | 0.4 to 0.7 s |
| 0.8 to 1 s, a bathroom or classroom | 0.7 to 1.05 s |
| 1.8 s, a hall | 1.5 to 1.7 s |
| 3 s, a church | 2.3 to 3.5 s, or a message that there are no pauses |

In small rooms speech itself fades about as fast as the echo, so the two are hard to tell apart. How far away the
microphone was can be told while it is close. Once the echo is as strong as the voice, more distance no longer changes
what is heard in the pauses. Trust your ears, and correct with `--echo` and `--distance`. Where the room is too dry to
tell, `echo_seconds` in the report is `null`.
