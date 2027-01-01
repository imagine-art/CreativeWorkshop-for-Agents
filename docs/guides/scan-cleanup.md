# Clean a scanned PDF before OCR

Use `document.scan.cleanup` for printed pages with a slight tilt or uneven lighting.
It produces a grayscale PDF and keeps the page order and displayed page sizes.
It fits straightened pages inside the original sheet, so the margins can grow slightly.

Try the included scan and compare the two files side by side. The registration
details should sit level and the dark band on the left should be lighter.

```sh
bin/cw run document.scan.cleanup conformance/fixtures/document/scan.pdf -o clean.pdf
```

For handwriting or diagrams, keep the original angle and just lighten shadows.

```sh
bin/cw run document.scan.cleanup scan.pdf --deskew false -o clean.pdf
```

To make the result searchable, run OCR separately.

```sh
bin/cw run document.ocr.searchable-pdf clean.pdf -o searchable.pdf
```

To do it all in one step, use `document.scan.searchable-copy`. It cleans the scan, adds
the searchable text and shrinks the file. The folder also gets the recognized text and a
picture of the first page, so you can check both against the original.

```sh
bin/cw run document.scan.searchable-copy scan.pdf -o out/
```

## Choosing the input

- Start with the original image-only scan. Pages with text, vector drawings,
  annotations or links and files with forms, bookmarks, layers or attachments
  are rejected to avoid losing content.
- Use the original for photographs, color markings or faint pencil writing.
  Check the result before OCR. Cleanup can lighten faint marks and does not
  correct perspective or turn sideways pages upright.
- The default is 200 dpi. Use `--dpi 150` for large sheets that exceed the
  25 million pixel limit per page. The supported range is 72 to 300 dpi.
