# Split a song into stems

To remix or sample a song, practise along with it, or make a karaoke track, take it apart into its vocals,
drums, bass and everything else, or keep only the voice or only the music.

```sh
bin/cw run audio.separate.stems song.mp3 -o stems.zip
bin/cw run audio.separate.vocals song.mp3 -o acapella.wav
bin/cw run audio.separate.vocals song.mp3 --keep instrumental -o karaoke.wav
```

On Windows use `bin\cw.cmd`. The ZIP holds `vocals.wav`, `drums.wav`, `bass.wav` and `other.wav`, and
`manifest.json` with each stem's peak level in dBFS. A peak of `null` means that stem is silent, like the
drums of a song sung without them. `other` is whatever is not voice, drums or bass: guitars, keys, strings,
effects. `--keep instrumental` gives drums, bass and other together.

Every file is a 24-bit WAV as long as the song and at its sample rate, so the stems line up with the original
sample for sample in an editor. Parts of a loud song can peak above full scale; those are saved as 32-bit float,
which cuts nothing off. The title, artist and other tags of the song are kept. A mono song gives mono stems. The
model, Demucs v4's htdemucs, works in stereo at 44.1 kHz; other recordings are converted for it and back. WAV,
FLAC, MP3 and Ogg files can be read; convert other formats first with `audio.format.convert`.

Speech counts as vocals, so `--keep instrumental` also takes a voice-over off its background music, and
`--keep vocals` takes the music off the voice.

It runs offline on the CPU. The first use downloads about 300 MB: the CPU build of PyTorch, Demucs and its
84 MB model. On four CPU threads a 3-minute song takes about a minute and a half and 1.5 GB of memory.
Recordings of up to 10 minutes are separated, which takes about 5 minutes and 3.3 GB of memory; split longer
ones first with `audio.edit.split`. The same song always gives the same files on the same computer; with a
different number of CPU threads, samples can differ by far too little to hear.

No separation is perfect. A little of one part can be heard in another, most often reverb or backing voices
left in the vocals, and a part the model doesn't know, such as a solo instrument, ends up in `other`.
