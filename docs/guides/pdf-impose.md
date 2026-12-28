# Print several PDF pages on one sheet

To put two pages side by side on A4, run

```sh
bin/cw run document.pdf.impose handout.pdf -o sheets.pdf
```

For four pages per sheet on US Letter, run

```sh
bin/cw run document.pdf.impose handout.pdf --pages_per_sheet 4 --paper us-letter -o sheets.pdf
```

On Windows, use `bin\cw.cmd` in place of `bin/cw`.

Print `sheets.pdf` at actual size with one PDF page per side, and turn off the
printer's own "pages per sheet" option. To fold sheets into a booklet, use
[document.pdf.booklet](pdf-booklet.md) instead. It changes the page order so
that the folded pages follow each other.

| Setting | Default | What it changes |
| --- | --- | --- |
| `pages_per_sheet` | `2` | Pages on each side of a sheet. Choose 2, 4, 6, 8, 9 or 16. |
| `paper` | `a4` | Sheet size. Choose `a3`, `a4`, `a5`, `us-letter` or `us-legal`. |
| `orientation` | `auto` | `auto` picks the sheet direction that keeps the pages largest. Choose `portrait` or `landscape` to decide yourself. |
| `binding` | `left` | Choose `right` to place pages from right to left, as for Arabic, Hebrew or Urdu. |
| `margin_mm` | `5` | Empty space along the edges of the sheet, 0 to 50 mm. |
| `gap_mm` | `5` | Empty space between the pages, 0 to 50 mm. |

## Page order

Pages fill each row before the next one starts. Six pages at four per sheet
give this result.

| Sheet | Binding left | Binding right |
| --- | --- | --- |
| 1, top row | 1, 2 | 2, 1 |
| 1, bottom row | 3, 4 | 4, 3 |
| 2, top row | 5, 6 | 6, 5 |

## What is kept

Each page is centered in its place and keeps its proportions, crop and
rotation. Text stays selectable and artwork stays sharp. Web links stay on
their text, and links inside the document lead to the new place of the page.
Printable annotations and form fields become static page content.

Bookmarks, screen-only notes, and links that open other files or run commands
are left out. A warning says how many links that were.

## When pages do not fit

The run stops if the margins and gaps leave less than a centimetre for a page.
If pages shrink below 35 percent of their size, the run finishes with a warning
that small text may be hard to read. Use fewer pages per sheet or larger paper.

PDFs with optional layers are refused, because hidden artwork could appear in
print. Export a copy without layers first.
