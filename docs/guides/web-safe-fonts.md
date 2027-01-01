# Check that a font works on websites

Chrome, Edge and Firefox check every web font before they use it. If the check fails, the page shows another font and the only message is in the browser console. `font.validate.web-safe` runs the same kind of check on your file before you publish it.

```bash
bin/cw run font.validate.web-safe MyFont.woff2 -o report.json
```

- `accepted` says whether the browsers should load the font, and `summary` says it in plain words.
- `problems` lists why the font would be refused. Each entry has the font table, if there is one, the message and how often it came up. The check stops at the first fault it cannot pass, so check again after a repair.
- `warnings` lists faults that do not stop the font from loading. Browsers correct the values or leave the table out.

A font with a broken `GDEF`, `GPOS` or `GSUB` table is accepted with a warning, because these browsers load those tables without checking them. Ligatures, joined letters or kerning may still be wrong.

## Limits

- It says nothing about Safari, which does not use this check.
- Each browser has its own version of the check, so an answer can differ slightly.
- Font collections, such as `.ttc` files, and fonts made only of bitmap pictures, such as some emoji fonts, are not accepted, because Firefox does not load them.
- In a WOFF2 file with a broken `GDEF`, `GPOS` or `GSUB` table, a few tables after it are not checked. Check the TTF or OTF file as well.
