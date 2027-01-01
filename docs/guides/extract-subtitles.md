# Take the subtitles out of a video

Many films, recordings and downloads carry their subtitles inside the video file.
Get them as a file of their own, to edit, translate or use with another copy:

```sh
bin/cw run video.subtitle.extract film.mkv -o film.srt
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

## Choose the subtitles

A video can hold several tracks. The default choice favours text tracks with
full dialogue. If the full subtitles are pictures and the only text track
translates signs, you get the signs alone. The result lists the other tracks
with their numbers.

```sh
bin/cw run video.subtitle.extract film.mkv --language urd -o film.srt
bin/cw run video.subtitle.extract film.mkv --track 3 -o film.srt
```

Use the language code stored in the video. Common codes such as `en` and
`eng` work interchangeably. If a short code finds no match, try the exact
code in the track list or choose the track by number.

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
