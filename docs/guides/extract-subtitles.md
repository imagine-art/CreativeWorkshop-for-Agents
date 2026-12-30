# Take the subtitles out of a video

Many films, recordings and downloads carry their subtitles inside the video file.
Get them as a file of their own, to edit, translate or use with another copy:

```sh
bin/cw run video.subtitle.extract film.mkv -o film.srt
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

## Choose the subtitles

A video can hold several. Without a choice you get the main ones, not a track that
only translates signs, and the result lists the others with their numbers.

```sh
bin/cw run video.subtitle.extract film.mkv --language urd -o film.srt
bin/cw run video.subtitle.extract film.mkv --track 3 -o film.srt
```

A language can have two letters or three, such as `en` or `eng`.

| Setting | Default | What it does |
| --- | --- | --- |
| `language` | the main subtitles | Takes the subtitles marked with this language. |
| `track` | `0` | Takes a track by its number, counted from 1. Used instead of `language`. |
| `format` | `srt` | `srt` opens everywhere, `vtt` is for websites, and `ass` keeps the most styling. |

## Put them back

After editing, attach them again with `video.subtitle.add-track`, or draw them into
the picture with `video.subtitle.burn-in`.

## When there is nothing to take

- **Words that are always visible** are part of the picture, not a track.
- **Subtitles from a DVD or Blu-ray** are often pictures of words. They cannot be
  saved as text, and you get a message that says so.

In both cases `video.subtitle.generate` can write new subtitles from the speech.
