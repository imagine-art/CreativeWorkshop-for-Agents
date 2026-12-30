# Inspect font kerning pairs and quality

Check whether a font has proper kerning before shipping it in a brand kit,
website, or layout. This inspects both OpenType pair positioning (specific
pairs and class-based kerning) and legacy kerning tables, then reports pair
counts, tightest and widest adjustments, script coverage, and an audit of
classic Latin pairs such as `AV`, `To`, `We`, `LT`, and `Va`.

```sh
bin/cw run font.inspect.kerning MyFont.ttf -o kerning.json
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

- **Tables and effective source.** Modern apps prefer OpenType `GPOS` kerning
  over the legacy `kern` table. The report inspects both and flags fonts that
  rely only on legacy kerning or have mismatched tables.
- **Common pair audit.** By default, 32 classic Latin pairs are checked so you
  can spot missing kerning at a glance. Pass `--audit-pairs "AV,To,We,LT"` to
  check your own list of two-character pairs instead.
- **Script filtering.** Pass `--script latn` to inspect only the kerning
  lookups active for a specific script tag.
- **Direction.** Use `--direction vertical` or `--direction both` to inspect
  vertical kerning alongside horizontal pairs. The default is horizontal.
  Every entry in `tightest_pairs`, `widest_pairs`, `pairs`, and
  `common_pair_audit.pairs` has a `direction` field (horizontal or vertical).
  With both, the same glyph pair can appear once for each direction. For
  example, AV with a horizontal adjustment of -80 and a vertical adjustment of
  +80 produces two entries; the values are never added together across axes.
  Pair counts count each glyph pair and direction separately. `summary_by_direction`
  contains separate statistics for each requested direction, while `summary`
  describes all of those individual entries together. The audit lists each
  requested character pair once per requested direction, horizontal first.
  Its summary counts the requested character pairs themselves: a supported pair
  is kerned if at least one requested direction has a nonzero adjustment.
- **Precedence.** Within one GPOS lookup, the first matching subtable and pair
  record wins, including an explicit zero adjustment. Later subtables in that
  lookup do not override it. A class-based subtable matches every valid pair
  whose first glyph it covers. Separate lookups accumulate adjustments only
  within the same direction.
- **Full export.** Pass `--include-all-pairs true` to include every resolved
  pair in the JSON output, or adjust `--top-pairs` to control how many
  tightest and widest pairs are shown.
