# RFC 0014: Find the fold and choose the pages in document.pdf.split-spreads

- **Status:** proposed
- **Affects:** `document.pdf.split-spreads@1`, [pull request #911](https://github.com/imagine-art/CreativeWorkshop-for-Agents/pull/911)

## Problem

`document.pdf.split-spreads` cuts every page at one place, `split_percent`, and it cuts every page of the file. Two things go wrong with real scans, and both runs succeed with a wrong result.

**The fold is not at the same place on every page.** A book rarely lies in the middle of the glass, and it moves between two scans. On an A4 sheet scanned sideways (842 points wide), a fold at 46% of the width lies 34 points, or 12 mm, from the middle. A cut at 50% then takes the first letters of every line off the right page and leaves them at the edge of the left one. No single `split_percent` is right for the whole book, and a person cannot name one per page.

**Not every page is a double page.** A scanned book often has single pages among the double ones: a title page, a plate, a fold-out scanned on its own. `keep_cover` spares the first page and no other. Every other single page is cut in two through its middle.

## Proposal

Add two optional settings to the `@1` contract. Both default to today's behaviour.

```yaml
find_fold: { type: boolean, default: false, description: "Cut each scanned page where its two pages meet instead of at split_percent. A page on which that does not show is cut at split_percent, and the result names it." }
pages: { type: string, default: '', description: "pages to cut (e.g. 1, 2-3, odd), or wide for every page that is shown wider than it is tall; blank cuts every page, and pages left out stay whole" }
```

**`find_fold`.** For a page that is a scan (pictures cover nearly all of it), the place to cut is looked for near the middle of the page, as the page is shown:

- at the fold, when it shows as a dark line from top to bottom between two empty stretches;
- otherwise in the middle of the empty band between the two blocks of print.

Where neither shows, for example when one of the two pages is empty, the page is cut at `split_percent` and a warning names the page. A page that is not a scan is always cut at `split_percent`, because it has no fold.

**`pages`.** The same words as in `document.pdf.rotate`, `document.pdf.crop` and the other PDF utilities: numbers, ranges, `odd`, `even`. One more word, `wide`, chooses every page that is wider than it is tall as it is shown, that is, after its crop and its rotation, which is the page the utility cuts and the one `split_percent` is measured on. The size stored in the file does not decide: a page stored 400 by 600 points and turned by 90 degrees is shown 600 by 400, so it is wide and it is cut. Its stored size alone would leave that double page whole. This is what tells a double page from a single one in most scanned books. Pages that are not chosen stay whole and keep their place. `keep_cover` still leaves the first page whole when it is chosen. A selection that names a page the file does not have is refused, as in the other utilities.

**What the result says.** Two more numbers next to `pages` and `bytes`: `spreads`, the number of pages that were cut, and `folds_found`, the number of them that were cut at a fold that was found.

## Compatibility

- Nothing breaks. Without the two settings, every file gives the same result as today, and the three existing settings mean what they mean now.
- No `@2` is needed. The contract goes from 1.0.0 to 1.1.0.
- `find_fold` is off by default on purpose: turning it on changes where existing scans are cut.
- Recipes that use the utility today do not name the new settings and are not affected.
- The result stays deterministic: the fold is found from the page alone, with no randomness.

## Alternatives

- **Find the fold by default.** Better results for people who do not know the setting, but it changes the output of runs that finish today, which a `@1` contract must not do.
- **Let `split_percent` take the word `auto`.** One setting instead of two, but the setting is a number today, and the fixed place is still needed for pages on which no fold shows.
- **A separate utility that reports where the fold is.** It would report one place per page, and `split_percent` takes one place for the whole file, so the answer could not be used without a further contract change.
- **Choose the pages with other utilities.** Taking the double pages out with `document.pdf.extract-pages`, cutting them and putting the file together again takes several runs for each stretch of pages, and bookmarks and links between the parts no longer lead anywhere.
- **Decide by the shape of each page without a setting.** Cutting only wide pages would be right for most scans and wrong for a book that is taller than wide when open, and it would change results for existing runs.

## Acceptance checks

- Without `find_fold` and `pages`, the result is the same file as before this change, for scans and for pages with text.
- With `find_fold`, a scanned double page whose fold lies away from the middle is cut at the fold, whether the fold shows as a line or only as an empty band, and also when the scanner stored the page on its side.
- With `find_fold`, a page with no visible fold is cut at `split_percent` and is named in a warning. A page that is not a scan is cut at `split_percent` without a warning.
- `pages: wide` cuts the wide pages and leaves the others whole and in place. Links and bookmarks to pages after them lead to the same pages as before.
- Wide is judged on the page as it is shown. A file of three pages: a cover, a page stored 400 by 600 points and turned by 90 degrees, and an upright page with a bookmark. With `pages: wide`, `keep_cover`, `split_percent: 40` and `right_to_left`, the result has four pages: the cover, two pages 360 and 240 points wide in that order, and the upright page. The upright page and its bookmark are both at page 4.
- A page that is wide as stored and turned upright is not cut by `pages: wide`.
- `pages` takes the same words as `document.pdf.rotate` and refuses the same mistakes with the same kind of message.
- When the selection leaves nothing to cut, the file comes back unchanged with a note.
- `spreads` and `folds_found` match what was done.
