# Make QR codes from a list

A restaurant has 40 tables, and each needs a code of its own.

```csv
table,room
1,Garden
2,Garden
3,Hall
```

```sh
bin/cw run design.code.qr-batch tables.csv --content "https://menu.example/?table={table}" --label "{room} {table}" -o codes.zip
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

The ZIP holds a file for every code, named after its label, and

- `sheet.html`: all codes with their labels on pages of A4 or Letter. Open it in a
  browser and print it at 100%. `size_mm` sets how large they are.
- `codes.json`: what each code holds, to check before you print.

How the list is read:

- The first row holds the headings. Write a heading in braces wherever you want
  its value, and `{row}` for the number of the entry.
- Without `content`, a column named text, url, link or code is used. A plain list
  with one link per line works too.
- Commas, semicolons and tabs are recognised, so a list saved by any spreadsheet
  works.
- Two entries with the same label get different file names. Two codes with the
  same content are reported, because that is often a mistake in the list.

Scan a few codes with a phone before you print hundreds. About 2 cm is the
smallest size that phones read well at arm's length. A longer link needs a larger
code. For a single code, use `design.code.qr`.
