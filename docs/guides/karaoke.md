# Make a karaoke or lyric video

Every word fills with colour while it is sung, the next lines are already there
to read, and three dots count down to the first word.

## You have a song

```sh
bin/cw run video.social.karaoke song.mp3 -o karaoke/
```

This takes the voice out, listens to it to write down the words, and makes the
video. The folder holds `song.video.mp4` and `song.words.vtt`. Everything runs on your
computer; the first run downloads the two AI models.

Sung words are hard to hear, so expect mistakes. In a test with an anthem of
two minutes, some words were wrong and about 30 seconds were not understood.
Correct the words in the `.vtt` file with a text editor, leave the times as they
are, and make the video again:

```sh
bin/cw run audio.separate.vocals song.mp3 --keep instrumental -o music.wav
bin/cw run video.generate.karaoke music.wav --lyrics karaoke/song.words.vtt -o karaoke.mp4
```

## You have the lyrics with times

```sh
bin/cw run video.generate.karaoke song.mp3 --lyrics song.lrc -o lyrics.mp4
```

With the song itself you get a lyric video, with its instrumental a karaoke
video. On Windows use `bin\cw.cmd`.

| File | Times of words |
| --- | --- |
| LRC | `[00:12.00]Only the line` or `[00:12.00]<00:12.00>Every <00:12.40>word<00:13.00>` |
| ASS | `{\k40}` before each syllable, as karaoke editors save it |
| VTT | `<00:00:12.400>` before a word, as `audio.transcribe.subtitles` writes it |
| SRT | only the line |

When only the line has a time, the words share it by their length and the result
says so.

## Change the look

- `--title` and `--artist` are shown before the singing. An LRC file can hold them.
- `--background photo.jpg` puts a picture behind the words, darkened.
- `--aspect 9:16 --width 1080` makes an upright video for phones.
- `--lines`, `--size`, `--color` and `--sung_color` change the words.
- `--delay 0.5` shows all words half a second later, `--delay -0.5` sooner.
- `--countdown false` leaves out the dots.

## Limits

- Urdu, Arabic and Hebrew words light up one by one; they do not fill gradually.
- The built-in font has Latin and Hindi letters. For others give `--font`, or a
  font from your computer is used.
- A line that is too long is broken into two, which then follow each other.
- You need the right to use a song before you publish a video with it.
