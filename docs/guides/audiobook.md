# Make an audiobook

Record each chapter as its own file, in any common format. This puts them
together as one M4A file with chapters, a cover and the same loudness from
beginning to end.

```sh
bin/cw run audio.generate.audiobook chapter1.wav \
  --extra_audio "chapter2.wav,chapter3.mp3" --titles chapters.txt --cover cover.jpg \
  --title "The Tide" --author "A. Writer" --narrator "N. Reader" -o the-tide.m4a
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

`chapters.txt` has one chapter name on each line, in the order of the
recordings. Without it, the chapters are called Chapter 1, Chapter 2 and so on.

- `--pause 3` leaves three seconds between chapters. The default is 1.5.
- `--quality small` makes a smaller file, and `high` suits books with music.
- `--loudness -16` makes the book louder. `--even_out false` leaves every
  recording as loud as it is.

Good to know:

- Each chapter gets one change of volume, so a whisper stays quieter than a
  shout. Sudden loud sounds are held back so that they do not crackle.
- The chapter times come from the sound itself, not from the length that a file
  claims, so they stay right in a long book.
- Apple Books takes files that end in `.m4b`. End the name after `-o` with
  `.m4b`, or rename the file. What is inside is the same.
- A damaged recording that ends too early is refused, so that no chapter loses
  its end unnoticed. A WAV or AVI file that was cut off cannot always be
  recognized.
- A video can be a chapter too. Only its first sound track is used, and the
  picture may be longer than the sound.
- A book has up to 200 chapters. Recordings with more than two channels become
  stereo.
- To clean noisy recordings first, use `audio.restore.denoise`.
