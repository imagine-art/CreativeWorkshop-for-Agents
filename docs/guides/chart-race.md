# Make a bar chart race video

Turn a table of numbers over time into a video where the bars grow, overtake each other and change places.
Everything runs on your machine with FFmpeg.

## The table

A CSV with headings. The first column names each moment, every other column is one bar, and the rows are in
time order:

```csv
Year,Atlas,Beacon,Cinder
2021,120,80,40
2022,180,210,90
2023,260,300,220
```

Values are zero or more. An empty cell keeps the value from the row above. Commas, semicolons and tabs work as
separators; a number such as `1,200` needs quotes in a comma-separated file.

## Run it

```bash
bin/cw run video.generate.chart-race users.csv --title "Monthly users" --suffix "k" --seconds_per_row 1.5 -o race.mp4
```

`--bars` sets how many are on screen, `--colors` gives the columns your own colours in order, and `--width 1080
--height 1920` makes a vertical video.

## Limits

- The video has no sound; add music with `video.audio.mix-in` or `video.audio.replace`.
- Negative values are refused.
- A video lasts at most 600 seconds.
- Names are written in Poppins, which covers Latin and Devanagari letters.
