# Make a photo calendar

Put twelve photos into a ZIP and name them in the order of the months: `01.jpg`,
`02.jpg` and so on.

```sh
bin/cw run document.generate.photo-calendar photos.zip --year 2027 -o calendar.pdf
bin/cw run document.generate.photo-calendar photos.zip --events birthdays.csv --language de --cover true -o kalender.pdf
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

Birthdays and dates come from a list, which you can save from any spreadsheet:

```csv
date,name,kind
1990-05-12,Ada,birthday
12-31,Party at our place
2027-08-20,Holidays begin
```

- A date without a year returns every year. With `birthday`, the calendar also
  shows how old the person gets.
- Three short names fit into one day, seven on landscape paper and one on
  square paper. If the events of a day need more space, the calendar stops and
  names the day. Use shorter names then, or write some of them in one row, such
  as `03-31,Dan and Eve`.

Good to know:

- Photos keep their shape. `photo_fit fill` crops them to the space, `whole`
  shows all of them with an empty edge.
- For a good print, a photo should be at least 2300 pixels wide on A4 and 3300 on
  A3.
- A school year begins with `--first_month 9`.
- For a wall calendar with a spiral, ask the print shop how much edge it needs
  at the top. The margin here is 5% of the paper.
- Public holidays are not included, because they differ from place to place. Add
  yours to the list.
