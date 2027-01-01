# Extract pictures from a PDF

Use `bin/cw run document.extract.images sheet.pdf --pages 1,11 -o pictures.zip`
to extract embedded pictures from pages 1 and 11. Omit `--pages` for all pages.

The PDF may store transparency separately from the picture. The extractor
restores the soft mask on matching PNGs. It keeps the original JPEG bytes.
JPEG has no alpha channel, so a JPEG extracted this way can show areas that
were transparent on the page. Keep the PDF if you need the masked appearance.
