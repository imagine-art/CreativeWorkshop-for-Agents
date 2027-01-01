# Audit a PDF before publishing it

The accessibility audit is a read-only structural check:

```sh
bin/cw run document.pdf.accessibility-audit providers/qpdf/tests/fixtures/accessibility-audit.pdf -o report.json
```

The two-page synthetic fixture has four findings: no document title or language,
a tagged figure on page 1 without alternate text, and an interactive widget on
page 1 without an alternate field name. The original PDF is not changed. A
finding is a successful inspection, not a failed command.

The JSON reports document language and title presence (document info or XMP),
whether the file declares itself tagged and carries a structure tree, the count
of existing Figure and Formula tags with missing Alt/ActualText, and visible page
widgets with missing alternate field names (TU). Page and annotation numbers are
one-based. An element number is its position in depth-first traversal, not a PDF
object number; a missing page is reported as null rather than guessed. A custom
role is resolved through the PDF 1.x RoleMap.

`structure.complete` and `forms.complete` describe whether the relevant checks
could be completed; neither is a conformance verdict. An untagged PDF, role or
tree cycle, unknown custom role, namespace-specific role, malformed object, or
traversal limit is reported as incomplete rather than implying all content passed.
Widgets hidden or marked non-viewable by annotation flags are counted separately.
Widgets with a valid numeric rectangle of zero width or height are not audited;
reversed corners with nonzero area still count as visible, even for empty fields.
A missing or malformed rectangle does not suppress a label check. A missing
form label means the terminal field has no nonempty TU tooltip; no field values
are included in the report. XFA forms are not inspected.

Recreate the fixture and a version with the four checked omissions corrected
using the provider environment:

```sh
.cw/envs/qpdf/bin/python providers/qpdf/tests/fixtures/make_accessibility_fixture.py
.cw/envs/qpdf/bin/python providers/qpdf/tests/fixtures/make_accessibility_fixture.py --fixed fixed.pdf
bin/cw run document.pdf.accessibility-audit fixed.pdf -o fixed-report.json
```

The corrected example has zero findings **within these limited checks**.
This is not a PDF/UA validator or WCAG certification. It does not assess reading
order, untagged images or text, correctness of alternative text, colour
contrast, language accuracy, or actual assistive-technology behavior. Review
those with a full accessibility checker and a screen reader before release.

## Further review

The structural checks are informed by the W3C PDF techniques for [text alternatives](https://www.w3.org/WAI/WCAG22/Techniques/pdf/PDF1),
[form labels](https://www.w3.org/WAI/WCAG22/Techniques/pdf/PDF10.html),
[default language](https://www.w3.org/WAI/WCAG21/Techniques/pdf/PDF16),
and [document title](https://www.w3.org/WAI/WCAG22/Techniques/pdf/PDF18).
The audit tests presence only; for example, it does not check the
DisplayDocTitle viewer setting required by the full title technique.
