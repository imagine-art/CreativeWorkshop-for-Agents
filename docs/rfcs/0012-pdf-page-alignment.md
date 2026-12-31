# RFC 0012: Match PDF pages across insertions and deletions

- **Status:** proposed
- **Affects:** `document.pdf.compare@1`, [issue #766](https://github.com/imagine-art/CreativeWorkshop-for-Agents/issues/766)

## Problem

Adding a cover shifts every page by one. Comparing by position then flags unchanged pages throughout the report.

## Proposal

Add an optional boolean setting, `align`, defaulting to `false`. With `align: true`, pair the longest consecutive run of pages with identical dimensions and matching visual previews. Repeat on each side of that run, keeping page order. For equally long runs, prefer the earliest start in the original, then the earliest in the revision. For example, if two identical pages become one, the first is paired and the second counts as removed. This rule gives a consistent answer even when the actual edit is ambiguous.

Pair the remaining pages in each gap by position. Compare each pair at the requested resolution and tolerance. Show both page numbers, using a dash for a missing side.

- `added_pages` counts revised pages without an original partner.
- `removed_pages` counts original pages without a revised partner.
- A pair with visual changes counts as changed, without adding to either total.

For example, revising A B C to X A B adds X and removes C. Both documents have three pages, but the report counts one addition and one removal. Filtering the report to changed pages leaves these counts intact.

## Compatibility

Omitting `align` or setting it to `false` keeps positional comparison, page labels and counts unchanged. Existing recipes need no edits or new contract version.

## Alternatives

Always aligning would change results for callers comparing fixed page positions. Matching each page independently could reuse a repeated page or pair pages out of order.
