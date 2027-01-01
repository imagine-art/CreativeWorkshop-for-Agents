# Make a timeline or project plan from a table

`design.chart.timeline` turns a CSV with dates into a timeline, also called a Gantt chart: who does what and when, the
programme of an event, or a piece of history.

```bash
bin/cw run design.chart.timeline plan.csv --title "Website launch" --group Team -o plan.svg
bin/cw run design.chart.timeline plan.csv --group Team --mark 2026-03-10 -o plan.svg
bin/cw run design.chart.timeline programme.csv --theme dark -o programme.svg
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`. For a picture, run `bin/cw run vector.render.raster plan.svg -o plan.png`.

## The table

The first column holds the names. The first two columns with dates are the start and the end. Other columns are left
alone, and `--group` takes one of them for the colours.

```csv
Task,Start,End,Team
Sketches,2026-03-02,2026-03-06,Design
Photos,2026-03-05,2026-03-11,Design
Build the pages,2026-03-09,2026-03-20,Web
Launch,2026-03-23,,Web
```

- A row without an end is a milestone and becomes a diamond.
- A table with one date in each row, such as a list of events, gives a diamond for each. If the table has other columns
  as well, say which one to draw: `--columns Day`.
- When a table has more than two columns with dates, name the two to draw: `--columns "Real start,Real end"`.
- For an Excel sheet, save it as CSV first.

## Dates

| Written as | Read as |
| --- | --- |
| `2026-03-04`, `4 Mar 2026`, `March 4, 2026`, `4.3.2026` | a day |
| `Mar 2026`, `2026-03` | a whole month |
| `1914` | a whole year, when all dates of the table are years |
| `2026-03-04 09:30` | a moment |
| `09:30`, `2:30 pm` | a time, for the programme of one day |

**The end is included.** Work from 2 to 6 March fills five days, and `Mar 2026` as an end goes on to the 31st.

**`3/4/2026` can be 3 April or March 4.** If another date in the same columns settles it, such as `25/12/2026`, that
is used for all of them. If nothing does, it stops and asks for `--dates day-month` or `--dates month-day`, because a wrong
guess would draw a wrong plan. When some dates could be read both ways, `dates_to_check` in the result shows how one of them was read.

A programme that ends after midnight works, such as `22:00` to `01:00`. If something also starts after midnight,
write the date in every cell:

```csv
What,Start,End
Doors,2026-03-20 18:00,2026-03-20 22:00
Party,2026-03-20 22:00,2026-03-21 01:00
Cleanup,2026-03-21 01:00,2026-03-21 02:30
```

## Limits

- At most 120 rows and eight groups, because more colours cannot be told apart.
- Dates go from the year 1000 to 2999, and years alone from 100.
- Names of months are read and written in English. Times with a time zone, such as `14:30Z`, are not read.
- Urdu, Arabic, Hindi, Chinese and others need a font with their letters: `--font NotoNaskhArabic.ttf`. When a letter is
  missing, it stops and names it.
