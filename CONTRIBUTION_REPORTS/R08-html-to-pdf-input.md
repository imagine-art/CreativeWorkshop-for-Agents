# R08: html-to-pdf accepted documents that are not HTML
Branch `html-to-pdf-wrong-input`, commit `693fc6a3`.

**Problem.** A PDF or Markdown input was reported as success and produced a PDF of file code or raw markup. DOCX and similar failed with a message about font characters.
**Implementation.** The adapter refuses PDF, zipped documents, RTF and old Office files by their first bytes, and Markdown, reStructuredText, LaTeX and Typst by file ending, with `input.unsupported` and a fix.
**Tests.** Provider tests 21 OK; unit suite 222 OK, 8 skipped; xhtml2pdf and recipe bindings 69 passed, 0 failed; validate passed. `markdown-to-pdf` recipe still works.
**Originality.** Open PRs touching `providers/xhtml2pdf` (#37, #260, #294) do not add this.

**PR title.** fix(xhtml2pdf): refuse documents that are not HTML
**PR description.** `document.convert.html-to-pdf` takes any Document, so a PDF or Markdown file was read as HTML and reported success with a PDF of file code or raw markup. Each is now refused, naming the format and what to do. Tested with the provider tests (21 pass), the unit suite (222 pass, 8 skipped) and the xhtml2pdf and recipe conformance bindings (69 pass).
