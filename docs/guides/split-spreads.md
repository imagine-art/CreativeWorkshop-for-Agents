# Separate facing pages

Run `bin/cw run document.pdf.split-spreads book.pdf --keep_cover true -o pages.pdf`.
Three spreads following the cover become six individual pages after it.
Choose `--right_to_left true` for a book read from the right. If the fold is
40% of the way across the visible sheet, use `--split_percent 40`.

Designed for scans. Each half shows a clipped view of the original page, so
the hidden half is still recoverable. Annotations and interactive fields on
split sheets are omitted. Use redaction for confidential information.

For a PDF with optional layers, export a flat copy first so hidden content stays hidden.
