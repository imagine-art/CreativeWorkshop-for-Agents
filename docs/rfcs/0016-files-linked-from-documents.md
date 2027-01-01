# RFC 0016: Keep the pictures and style sheets a document links to

- **Status:** proposed
- **Affects:** `pipeline@1` (what `document.convert.html-to-pdf` is given)

## Problem

`document.convert.html-to-pdf` and `document.convert.markdown-to-pdf` stop on any page that links to a picture or style sheet saved next to it:

    conversion stopped because these files could not be loaded and would be missing from the PDF: pic.png

The engine copies the document into the store, from where the link leads nowhere. RFC 0003 solved the same problem for SVG.

## Proposal

Before `document.convert.html-to-pdf` runs, the pipeline puts the linked files into the page as `data:` URIs. The page is the person's HTML, or HTML that an earlier step made from their document. Links are resolved from the folder of the person's file.

- `<img src>` and `<link rel="stylesheet" href>` only. Everything else in the page stays byte for byte.
- The containment rules of RFC 0003: relative links, in that folder or below it, also after following symlinks. Never a web address or an absolute path.
- Pictures are PNG, JPEG, GIF, WebP or self-contained SVG, checked by content. Up to 25 MB each.
- A style sheet must end in `.css` and name no other file.
- All copies together stay within 80 MB.
- A link that does not qualify stays as written, so the tool refuses the page and names it, as today.
- A page with `<base href>` or in UTF-16 is left as it is.

## Compatibility

- A page without qualifying links is stored and cached as before.
- A page with them converts where it failed. Its cache key covers the linked files, so editing a picture gives a new PDF.

## Not covered

- `document.convert.markup` to DOCX, ODT or EPUB still refuses Markdown with linked pictures.
- Pictures and fonts named inside a style sheet.

## Acceptance checks

`tests/test_linked_documents.py`, including:

- A file name written with HTML entities (`caf&eacute;.png`, `caf&#233;.png`) is decoded and found, as the
  literal and percent-encoded forms are.
- After a linked picture changes, `plan` and `run` no longer serve the cached PDF.
- A style sheet that names another file, through `@import` or `url()`, is not embedded.
