# Separate facing pages

A book laid open on a scanner gives a PDF with two book pages on every page. So
does a handout printed two pages to a sheet. Such a file is hard to read on a
phone, and the page numbers of the file do not match those of the book.

Run `bin/cw run document.pdf.split-spreads book.pdf --keep_cover true -o pages.pdf`.
Three spreads following the cover become six individual pages after it.
Choose `--right_to_left true` for a book read from the right. If the fold is
40% of the way across the visible sheet, use `--split_percent 40`.

On Windows, use `bin\cw.cmd` in place of `bin/cw`.

| Setting | Default | What it changes |
| --- | --- | --- |
| `split_percent` | `50` | Where to cut, as a percentage of the width from the visible left edge: `50` is the middle, `40` is left of it. |
| `right_to_left` | `false` | `true` puts the right half first, for a book read from right to left, such as Arabic, Hebrew or manga. |
| `keep_cover` | `false` | `true` leaves the first page whole. |

## What stays, and where it goes

Nothing is drawn again. Both halves show the page they came from, each through
a frame of its own, so a scan is as sharp as it was and is stored once: the
file hardly grows.

- Words that can be selected, such as the text of a typeset page or the text a
  scan got from OCR, are divided between the two pages. A search or a copy on
  one page does not find the words of the other.
- Links, comments, highlights and form fields go to the page they are on. One
  that lies across the cut goes to the page that holds most of it.
- Bookmarks and links that lead to a spot on the second half of a double page
  lead to the page it has become. A bookmark made for a whole page leads to
  the first of its two pages in reading order.
- The title, attached files and page labels stay. Page labels start where they
  started before, and the numbers run on over the new pages.

The whole picture of a scanned double page is still in the file, and each page
shows its half of it, so the hidden half is still recoverable. Do not rely on
the cut to hide a page from someone. Use `document.pdf.redact` for confidential
information.

For a PDF with optional layers, export a flat copy first so hidden content stays hidden.
Password-protected PDFs are refused. Remove the password with
`document.pdf.decrypt` first. A signed PDF loses its signature, because its
pages change, and the run says so. A file in which nothing is cut comes back
byte for byte as it was, so its signature still holds.
