# Add a clickable Table of Contents page to a PDF

Use `document.pdf.table-of-contents` to prepend a formatted, clickable Table of Contents page (or pages) at the front of a PDF document.

```sh
bin/cw run document.pdf.table-of-contents report.pdf -o report-with-toc.pdf
bin/cw run document.pdf.table-of-contents book.pdf --title "Contents" --max_depth 2 --dot_leaders true -o book-toc.pdf
```

When the PDF already has outline bookmarks, they are used and shifted automatically to match the inserted TOC pages. When a PDF has no bookmarks, visible page headings are sampled as a fallback.

- `title`: heading printed at the top of the TOC (default `Table of Contents`).
- `max_depth`: deepest heading level to include, 1 to 6 (default `3`).
- `dot_leaders`: draws dotted lines between titles and page numbers (default `true`).
- `page_offset`: shifts displayed page numbers to account for the inserted TOC pages (default `true`).
- `font_size`: base font size in points, 8 to 18 (default `11`).
