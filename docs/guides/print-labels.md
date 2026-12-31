# Print labels from a list

Wedding invitations, a mailing, jam jars or name badges: keep the list in a
spreadsheet and save it as CSV.

```csv
name,company,street,city,postcode
Ada Lovelace,,12 St James's Square,London,SW1Y 4JH
Charles Babbage,Analytical Engines Ltd,1 Dorset Street,London,W1U 4EG
```

```sh
bin/cw run document.generate.labels guests.csv --text "{name}\n{company}\n{street}\n{city} {postcode}" -o labels.pdf
bin/cw run document.generate.labels badges.csv --sheet letter-8 --text "{first} {last}\n{team}" \
    --align center --size 24 -o badges.pdf
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

Choose the sheet you bought with `sheet`. The names say the paper and how many
labels it holds, and the settings list the Avery number of each, such as
`a4-21` for L7160 and `letter-30` for 5160. Other makers sell the same sizes under
the same numbers. For any other sheet, set `sheet custom` and measure one label
and the gap between two.

How the words are set:

- A line whose columns are empty, such as a missing company, is left out. A cell
  with several lines, such as a street over two lines, keeps them.
- Every line stays on one line. A label with more words is set smaller, down to
  5 points; a row that does not fit even then is named, so you can shorten it.
- Addresses in Arabic, Urdu or Hebrew start on the right, and a postcode in
  digits keeps its order.
- Letters that no installed font has are named instead of being printed as
  empty boxes. Give a font that has them with `--font`.

Before you print on the labels:

1. Print one page with `--outlines true` on plain paper at 100 percent ("actual
   size", not "fit to page").
2. Hold it against a sheet of labels in front of a light. If the printer prints a
   little off, move everything with `shift_x_mm` and `shift_y_mm`.
3. Use `start 8` to begin at the eighth label of a sheet that was used before.
   `copies 21` fills a whole `a4-21` sheet with one return address.
