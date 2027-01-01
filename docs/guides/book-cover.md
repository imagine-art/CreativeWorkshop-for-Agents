# Print a paperback cover

Supply a PDF in front, back, optional spine order. Flatten forms, layers and
annotations and remove links first. The output has one page without marks.

Try the included sample with the default dimensions.

```sh
bin/cw run document.generate.book-cover conformance/fixtures/document/cover.pdf -o spread.pdf
```

Each finished panel is 152 × 229 mm. Include 3 mm bleed on the top, bottom and
outer edge of each panel, so each source page measures 155 × 235 mm. The 200
interior pages use 100 leaves at 0.1 mm each. This estimates a 10 mm spine.
The result is 320 × 235 mm with a 314 × 229 mm trim box. The blue back goes
on the left and the red front on the right. Without page three the spine is white.

Use the printer's spine measurement when available. For a right-bound book
with a 12 mm spine, supply a 12 × 235 mm third page and run

```sh
bin/cw run document.generate.book-cover art.pdf --binding right --spine_mm 12 -o cover.pdf
```

A positive spine width overrides the estimate. Otherwise the tool rounds odd
page counts up to a whole leaf before multiplying by thickness_mm. Confirm the
estimate with your printer. Exact placement allows 0.01 mm of rounding.
Use --placement crop to fill each panel proportionally and cut off excess
artwork equally on opposite edges. Check that important text stays inside trim.
