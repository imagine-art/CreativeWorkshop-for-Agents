# Take the empty pages out of a scan

A scanner that reads both sides puts an empty page behind every single-sided
sheet.

```sh
bin/cw run document.pdf.remove-blank-pages scan.pdf -o clean.pdf
bin/cw run document.pdf.remove-blank-pages book.pdf --keep_pairs true -o book-clean.pdf
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

The result lists the numbers of the pages that were taken out, so you can look
them up in the original.

A page counts as empty when nothing is written on it. That includes pages with

- yellow, gray or patterned paper in an even shade,
- specks of dust and shadows along the edges of the scan,
- pale writing that shines through from the other side.

These always stay: pages with a note, a comment or a form field, and pages that
are dark all over.

- A page number alone is content, so the page stays. To take such pages out as
  well, raise `tolerance` to about 0.05. Try it on a copy and check the list.
- A page with only a faint pencil note, or with only a line of print in the outer
  3% of the paper, can be taken for empty. When no mark may get lost, set
  `tolerance` to 0. Then a page goes only when it has one even shade up to its
  edges, and a single speck keeps it.
- Bookmarks and links to pages that stay keep working.

For a double-sided print, `keep_pairs` takes out a sheet only when both sides
are empty. Otherwise fronts and backs would change places.
