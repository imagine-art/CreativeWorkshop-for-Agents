# R04: linked pictures and styles in PDF
Branch `linked-pictures-in-documents`, commit `eb1c9db1`.

**Problem.** HTML converted to PDF silently lost local pictures and stylesheets.
**Implementation.** Embeds `img src` and stylesheet links, reusing the RFC 0003 folder containment; 25 MB per picture, 80 MB total. Adds RFC 0007.
**Tests.** 9 in `tests/test_linked_documents.py`; suite 231 OK, 8 skipped; conformance for xhtml2pdf, pandoc and recipes 70/70; PDFs checked by eye.
**Originality.** Not found.

**PR title.** fix: keep linked pictures and styles when making a PDF
**PR description.** Files beside the HTML document are now included in the PDF, within the same containment rules as RFC 0003. See docs/rfcs/0007.
