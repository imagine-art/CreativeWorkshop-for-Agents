# Animated titles, names and credits

`video.composite.titles` puts many titles on a video in one run. You write them in a text file: who is speaking, where
you are, what the film is called, and the credits at the end.

```bash
bin/cw run video.composite.titles film.mp4 --titles titles.txt -o film-with-titles.mp4
bin/cw run video.composite.titles film.mp4 --titles titles.txt --style box --accent_color "#E5484D" -o film-with-titles.mp4
```

## The file

```text
0:00-0:04 title
A Day on the River
Filmed in Lahore, spring 2026

0:05-0:10 name
Sara Khan
Boat builder

0:12 place
Ravi River
Lahore, Pakistan

2:30 credits
Directed by: Sara Khan
Music: Ali Raza

Thanks to
The boat families of the Ravi
```

Each title starts with its time and its kind. Its words are on the lines below, and an empty line comes before the next
title. Save the file as UTF-8 `.txt`.

| Kind | Where it stands | Lines |
|---|---|---|
| `name` | lower third, left or right (`--side`) | up to 3, the first is large |
| `title` | the middle of the picture | up to 3, the first is large |
| `place` | the top, on the same side as names | up to 3, the first is large |
| `credits` | rolls from the bottom to the top | up to 300 |

In credits, `Music: Ali Raza` becomes a role and a name side by side. Any other line is a heading, and an empty line
is a gap.

Times are `minutes:seconds` or `hours:minutes:seconds`, with an optional fraction such as `0:05.5`. Without an end, a
name stays for 5 seconds and a title or a place for 4, longer when there is much to read, and never into the next one of
its kind. Credits without an end roll until the video ends.

## What you can rely on

- Long lines are wrapped, and get smaller when that is not enough. Words never run off the picture.
- A line that looks like a time but cannot be read stops the run with its line number. So does a title after the end of
  the video, two titles in the same place at the same time, and credits that would roll too fast to read. A title that
  only ends too late is shortened, and `notes` in the result says so.
- Urdu, Arabic and other scripts use a font from your computer. Give your own with `--font`. The run stops when no
  font has a letter.
- The sound is copied when it is AAC and encoded to AAC otherwise. The picture is encoded again. Only the first audio
  stream is kept.

For vertical videos, where an app covers the bottom, raise the names with `--margin 20`. For a single line that stays on
the whole video, `video.composite.text-overlay` is simpler.
