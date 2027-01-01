# Make a chart from a table

`design.chart.from-table` turns a CSV into a chart for slides, reports, posts and videos.

```bash
bin/cw run design.chart.from-table visitors.csv --title "Visitors per month" -o chart.svg
bin/cw run design.chart.from-table survey.csv --type bar --stack share -o survey.svg
bin/cw run design.chart.from-table costs.csv --type donut --theme dark -o costs.svg
bin/cw run design.chart.from-table sales.csv --highlight Japan --note "Source: annual report" -o sales.svg
```

For a picture, run `bin/cw run vector.render.raster chart.svg -o chart.png`.

## The table

The first column holds names, dates or numbers. Every other column with numbers is a series.

```csv
Month,Museum,Garden
January,1200,340
February,1850,410
```

- Commas, semicolons, tabs and `|` work as separators, and both `1,234.5` and `1.234,5` are understood.
- A column with both `1.20` and `2,30` stops with an error, because one of them would be drawn wrong. `1,234` alone can mean two things: the
  other numbers decide, and then the separator. If only the separator does, the result says how it was read in `numbers_to_check`.
- `$1,200`, `42%` and `(80)` for minus 80 are numbers. When all numbers have the same sign, the chart shows it.
- An empty cell is a gap in a line, not a zero.
- Dates such as `2026-03-31`, `31.3.2026`, `Mar 2026` and `2026-03-31 14:30` get their true distance on a line chart. `3/4/2026` can be two
  days, so it only counts as a date when another one in the column, such as `3/15/2026`, settles the order.
- Columns with words are left out, and the result names them.
- For an Excel sheet, save it as CSV first.

A table without headings is fine too, except when it could be read both ways: a first row that holds only years is taken
as headings.

## Honest charts

- Columns, bars and areas start at zero. A line does not have to.
- There are at most eight series, or three in a scatter chart, because more colours cannot be told apart. Pick some with
  `--columns`. The colours were chosen for people with colour blindness.
- A pie shows its seven largest parts and puts the others together as "Other".
- Parts of a whole cannot be negative, so it stops instead of drawing them.

## Fonts

Latin, Greek and Cyrillic letters work at once. For Urdu, Arabic, Hindi, Chinese and others, give a font that has the
letters: `--font NotoNaskhArabic.ttf`. When a letter is missing, it stops and names it, so that no chart has empty boxes.
