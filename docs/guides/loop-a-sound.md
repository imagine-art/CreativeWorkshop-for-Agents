# Make a sound loop

`audio.edit.loop` makes a sound that can repeat for as long as you like, without a click, a gap or a jump where it
starts again. Use it for rain behind a video, an engine in a game, or music on a menu screen.

```bash
bin/cw run audio.edit.loop rain.mp3 -o rain-loop.wav
bin/cw run audio.edit.loop rain.mp3 --overlap 5 --repeats 20 -o long-rain.wav
bin/cw run audio.edit.loop song.mp3 --style music --shortest 20 -o menu-music.wav
```

- `--style blend` fades the end into the beginning. It suits sounds without a beat: rain, wind, a crowd, a room, a
  drone. Silence and fades at the ends of the recording are left out first, as they would be heard in every round.
- `--style music` looks for two beats, whole bars apart, around which the music sounds alike, and keeps what is
  between them. An intro and an ending are normally left out. It needs a clear beat and parts that return. When there
  are none, it stops and says so.
- `--overlap` is how long the fade of `blend` takes. Use more when the sound changes slowly, such as waves.
- `--repeats` writes several rounds into one file, for a player that cannot repeat by itself.

The result is a WAV file. Keep it as WAV, FLAC or Ogg: MP3 adds a short silence at both ends, which brings the gap back.

To hear the place where it starts again, write two rounds with `--repeats 2` and listen to the middle.
A loud, single sound such as a dog barking is heard again in every round. Cut it out first with `audio.edit.trim`.
