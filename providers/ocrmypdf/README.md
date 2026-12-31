# Make an archival PDF/A copy

```sh
bin/cw add ocrmypdf
bin/cw run document.pdf.to-pdfa conformance/fixtures/document/archive-source.pdf -o archive.pdf
```

This produces PDF/A-2b, a visual-preservation profile for long-term archiving.
It uses the internal PDF/A backend with OCR disabled and optimization off;
there is no Ghostscript, Tesseract or other system binary requirement, and
nothing is uploaded. The provider reopens and validates the actual output
bytes, not only the PDF/A metadata. An already validated PDF/A-2b file is
copied byte for byte. The input never changes.

The synthetic two-page fixture uses the repository's Workshop Sample font,
a generated scan-like image, and an example.org URI link. The successful
conversion keeps the original page dimensions and selectable text; the second
page remains image-only with no added OCR text. The fixture was made with
ReportLab and Pillow, then combined and given a URI link using pikepdf;
neither ReportLab nor any system font is required at runtime.

## Limits

This is deliberately a strict first version, not a universal PDF/A repair
tool. Some ordinary PDFs cannot be confirmed by the internal validator,
including documents with missing fonts or PDF constructs it does not check.
Such inputs fail; no ordinary PDF is mislabeled or returned as archival.
Export a PDF/A-ready document from the authoring application if conversion
cannot be confirmed.

To avoid silent loss, the converter refuses encrypted or signed source files,
interactive forms, non-link annotations, hidden links, embedded attachments,
active actions and an existing output intent when the source does not already
pass PDF/A-2b validation. Only visible URI links are supported for conversion.
Archival conversion can update metadata and annotation print flags to meet
the profile; it does not promise byte-identical page content or colour
appearance for every PDF. It checks page geometry, presence of existing
structural tags and visible URI links. PDF/A-2b does not certify PDF/UA
accessibility.

For critical archival workflows, run an independent validator and inspect the
output in a reader. The sample has been checked with veraPDF 1.30.4:

```sh
verapdf -f 2b archive.pdf
```

Further reading: the [upstream PDF/A conversion guide](https://ocrmypdf.readthedocs.io/en/stable/cookbook.html)
and [veraPDF CLI documentation](https://docs.verapdf.org/cli/).
