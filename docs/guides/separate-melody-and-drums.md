# Separate the melody from the drums

```sh
bin/cw run audio.separate.melody-drums loop.wav -o parts/
bin/cw run audio.separate.melody-drums song.mp3 --strictness 3 --format flac -o parts/
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

The folder holds `melody` and `drums`. Use them to swap the beat of a loop, to
make drums louder in a finished mix, or to give a beat or chord search a cleaner
sound to listen to.

This looks at the shape of a sound, not at the instrument: what rings goes to
`melody`, what hits goes to `drums`. It takes seconds, works on any computer and
downloads no model. Some things follow from that:

- The attack of a piano or guitar note lands in `drums`, and the ring of a
  cymbal or a tuned bass drum in `melody`.
- With `strictness` 1, mixing both tracks back together reproduces the sound
  within 24-bit rounding and any gain reduction reported in `lowered_db`.
- With 2 to 4 the parts are cleaner, and what belongs to neither is left out.

If you need the bass, the voice and the drums as separate instruments, use
`audio.separate.stems`. It takes longer and sounds better.

When a part would be louder than a file can hold, both are lowered by the same
amount, which the result shows as `lowered_db`.
