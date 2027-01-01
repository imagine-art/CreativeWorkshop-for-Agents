# Find text too close to the cut

Even when a brochure has enough bleed, a footer 1 mm from the cut can be
at risk. To check for a 3 mm safety margin, run this from the repository root.

```sh
bin/cw run document.pdf.text-safety brochure.pdf --margin_mm 3 -o review/
```

Open `review/brochure.document.pdf`. The blue line shows the finished edge.
Red rectangles identify text to check in the original design. The preview
uses a scaled image of each page and omits annotations. Print from your
original after making any corrections.

The default clearance is 3 mm. Set `--margin_mm 0` to find only text
extending beyond an edge. An exact match to the requested clearance passes.

For example, a footer crossing the left cut and a job label printed entirely
in the waste area outside the TrimBox are both flagged at a zero margin.
The red boxes and negative clearances indicate text beyond the blue cut
line, not necessarily a design mistake. Correct the footer if it must
survive trimming; leave an intentional printer label in the waste area
after confirming it with the printer.

## Read the report

In `review/brochure.report.json`, start with `pages_with_issues`. Page
numbers start at one. Each page records the reference used for the cut.
An explicit `TrimBox` gives `trim_box`. If it is absent, `visible_crop`
means the visible page is the reference. Check that assumption with the
printer, especially if the artwork includes bleed.

- `bounds_mm` gives the left, top, right and bottom coordinates of the text
  run, measured from the top left of the displayed page after rotation.
- `clearance_mm` lists only the affected edges. For example, `{"left": 1}`
  means 1 mm inside the left cut. A negative value extends past the cut.
  The comparison uses distances rounded to four decimal places in millimetres.
- `runs_checked` counts distinct text bounds. A zero means the page needs
  visual review, even if the list of findings is empty.

Text bounds estimate the space occupied by letters. They can include space
around a glyph or behind other artwork. The check skips invisible text
rendering mode and fully transparent runs. It cannot read text in scans or
lettering drawn as paths. Inspect those visually.
