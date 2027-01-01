# Check a PDF before printing

Run this from the repository root. On Windows use `bin\cw.cmd` in place of `bin/cw`.

```sh
bin/cw run document.pdf.preflight providers/pymupdf/tests/fixtures/preflight.pdf --min_bleed_mm 3 -o report.json
```

The two sheets use the same 144-pixel grid. At 32 points wide it prints at
324 dpi. At 144 points wide it drops to 72 dpi. Only the second sheet needs
review. It also has a wider trim, a left bleed of 1.058 mm and an unembedded
Helvetica font. The input PDF stays unchanged.

Read `pages_with_issues` for the page numbers, then `pages[].issues` for the
reasons. Page and image numbers start at one. Image numbers follow placement
order on each page. A finding is a successful check and produces JSON.

| Check | How to read the result |
| --- | --- |
| Resolution | `min_dpi` defaults to 300. Each placement is measured along both image axes, including rotated pictures. `low_image_dpi` gives both resolutions and the pixel dimensions. A degenerate placement can give `unknown_image_dpi`. |
| Fonts | `font_not_embedded` identifies a font resource with no embedded font file, including standard PDF fonts. Type 3 glyphs are defined in the PDF. Resources can include unused fonts. |
| Size | `trim_size_mm` includes page rotation. `page_size_mismatch` indicates a difference over 0.1 mm from the first usable trim size. |
| Bleed | `min_bleed_mm` defaults to zero. A positive value requires explicit TrimBox and BleedBox entries. `insufficient_bleed` lists the short edges in the unrotated sheet. |

Omitted trim and bleed boxes default to the crop box for measurements.
A positive bleed target also reports `missing_trim_box` or `missing_bleed_box`.
Even with no bleed target the report flags malformed or empty boxes, boxes
outside the media sheet and trim extending beyond the bleed.

These checks cover page geometry, font resources and image placement.
Inspect the artwork at the trim edges separately. A bleed box alone cannot
show whether the ink reaches it. The report does not certify PDF/X compliance.

## Find areas above a printer's ink limit

```sh
bin/cw run document.pdf.ink-coverage brochure.pdf --limit_percent 300 --dpi 144 -o review/
```

Open the PDF in `review/` to locate the pink areas on a grayscale copy of each
page. The JSON report lists the one-based `pages_over_limit`. For each page,
`peak_percent` is the highest combined cyan, magenta, yellow and black coverage
at one pixel. `area_over_limit_percent` is the percentage of the visible page
above the limit, including the paper in the page area. The report also gives the
exact pixel counts. A flagged page is a successful result.

Use the limit your printer provides, from 1 to 400 percent (default 300).
At 300%, a solid patch of 100% cyan, magenta and yellow with no black is on
the limit and stays clear. Adding 100% black brings that patch to 400%.
If it covers half an otherwise blank page, the report shows a peak of 400%
and an area above the limit of 50%.

This is a rendered estimate of the displayed crop and rotation, excluding
annotations. Fine marks may need higher sampling resolution (36 to 300 dpi,
default 144). Lower it for sheets above 16 million pixels or 16,000 pixels
on either axis. Each rendered CMYK channel is an 8-bit sample (0 to 255),
so coverage close to the limit can differ from the nominal PDF ink values.
For example, a solid fill of 78% cyan, 69% magenta, 67% yellow and 87% black
totals 301% in the PDF, but the pinned renderer measures 299.61% at 72 dpi.
It is highlighted at a 299% limit, not at 300%. Higher dpi samples more
detail, not more levels per channel. For borderline values, use a print
preflight that measures actual separations. Press profiles, overprinting
and spot inks may produce different plate values. Use the original PDF
for printing.

# Add cut marks for printing

```sh
bin/cw run document.pdf.print-marks providers/pymupdf/tests/fixtures/print-marks.pdf --length_mm 6.35 --gap_mm 5.85 -o marked.pdf
```

This adds eight fine, solid black vector cutting marks to each page, aligned
with the corners of its existing TrimBox. Each mark defaults to 5 mm long;
the default clear gap is 2 mm from the original visible page (CropBox).
An additional 0.5 mm of paper beyond the marks prevents clipping. The example
adds 12.7 mm of paper on each side, including on the rotated second page.

The artwork stays at its original scale and position relative to its trim.
The original effective trim and bleed boxes stay the same, including when
they originally defaulted to the CropBox. The output's MediaBox and CropBox
are enlarged; previously clipped artwork remains clipped. Text, links and
bookmarks are retained. The marks do not create bleed: check that the original
artwork actually reaches the required bleed edges before printing.

The input is not modified. Export an unlocked, unsigned PDF with the complete
bleed visible before running this operation. Invalid page boxes or annotations
outside the original visible page are rejected instead of silently moving
content. This is not a PDF/X certification tool.
