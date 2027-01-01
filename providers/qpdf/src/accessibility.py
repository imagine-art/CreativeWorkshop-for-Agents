"""Read-only structural accessibility checks, not PDF/UA validation."""
from decimal import Decimal

import pikepdf


# Bound traversal of malformed or extremely large structure trees.
MAX_NODES = 100_000
MAX_DEPTH = 128
# Standard structure types from PDF 1.x. Unmapped custom roles cannot be
# interpreted reliably, so they must not silently count as checked.
STANDARD_ROLES = {"/" + role for role in (
    "Document Part Art Sect Div BlockQuote Caption TOC TOCI Index NonStruct Private "
    "P H H1 H2 H3 H4 H5 H6 L LI Lbl LBody Table TR TH TD THead TBody TFoot "
    "Span Quote Note Reference BibEntry Code Link Annot Ruby RB RT RP Warichu WT WP "
    "Figure Formula Form").split()}


def _dictionary(value):
    return isinstance(value, pikepdf.Dictionary)


def _text(value):
    return isinstance(value, pikepdf.String) and bool(str(value).strip())


def _name(value):
    return str(value) if isinstance(value, pikepdf.Name) else None


def _finding(findings, code, **location):
    findings.append({"code": code, **location})


def _title(pdf, findings):
    info = pdf.trailer.get("/Info")
    if _dictionary(info) and _text(info.get("/Title")):
        return "document_info"
    # XMP may be the only source of a title. Do not save metadata or docinfo.
    if pdf.Root.get("/Metadata") is not None:
        try:
            with pdf.open_metadata(set_pikepdf_as_editor=False, update_docinfo=False,
                                   strict=True) as metadata:
                title = metadata.get("dc:title")
                if isinstance(title, str) and title.strip():
                    return "xmp"
        except (ValueError, TypeError, KeyError, SyntaxError, pikepdf.PdfError):
            _finding(findings, "metadata_unreadable")
    _finding(findings, "missing_document_title")
    return None


def _resolve_role(role, role_map):
    """Resolve custom tag names through the PDF 1.x RoleMap, without following cycles."""
    seen = set()
    while role in role_map:
        if role in seen:
            return None
        seen.add(role)
        role = _name(role_map[role])
        if role is None:
            return None
    return role


def _structure(pdf, findings):
    mark_info = pdf.Root.get("/MarkInfo")
    marked = _dictionary(mark_info) and mark_info.get("/Marked") is True
    if not marked:
        _finding(findings, "not_marked_as_tagged")
    root = pdf.Root.get("/StructTreeRoot")
    result = {"marked_as_tagged": marked, "tree_present": _dictionary(root),
              "complete": False, "elements_checked": 0, "figures_checked": 0,
              "formulas_checked": 0, "missing_alternate_text": 0}
    if not _dictionary(root):
        _finding(findings, "missing_structure_tree")
        return result
    kids = root.get("/K")
    if kids is None or (isinstance(kids, pikepdf.Array) and not len(kids)):
        _finding(findings, "empty_structure_tree")
        return result
    role_map = root.get("/RoleMap", pikepdf.Dictionary())
    if not _dictionary(role_map):
        _finding(findings, "invalid_role_map")
        return result
    # Namespace-specific role maps (PDF 2.0) are outside these structural checks.
    complete = True
    if root.get("/Namespaces") is not None:
        _finding(findings, "structure_namespaces_not_checked")
        complete = False
    pages = {page.obj.objgen: n for n, page in enumerate(pdf.pages, 1)}
    seen = set()
    stack = [(kids, None, 0)]
    visits = 0
    while stack:
        value, page, depth = stack.pop()
        visits += 1
        if visits > MAX_NODES:
            _finding(findings, "structure_limit_reached")
            complete = False
            break
        if depth > MAX_DEPTH:
            _finding(findings, "structure_depth_limit_reached")
            complete = False
            continue
        # Integer content references are not structure elements.
        if type(value) is int:
            continue
        if not (_dictionary(value) or isinstance(value, pikepdf.Array)):
            _finding(findings, "invalid_structure_child", page=page)
            complete = False
            continue
        ref = value.objgen
        if ref != (0, 0):
            if ref in seen:
                _finding(findings, "repeated_structure_reference", page=page)
                complete = False
                continue
            seen.add(ref)
        if isinstance(value, pikepdf.Array):
            length = min(len(value), max(0, MAX_NODES - visits - len(stack)))
            if length < len(value):
                _finding(findings, "structure_limit_reached")
                complete = False
            stack.extend((value[i], page, depth + 1) for i in range(length - 1, -1, -1))
            continue
        if _name(value.get("/Type")) in ("/MCR", "/OBJR"):
            continue
        pg = value.get("/Pg")
        if _dictionary(pg):
            page = pages.get(pg.objgen)
        role = _name(value.get("/S"))
        if value.get("/NS") is not None:
            _finding(findings, "namespace_role_not_checked", page=page)
            complete = False
            role = None
        elif role is None:
            _finding(findings, "missing_structure_role", page=page)
            complete = False
        else:
            role = _resolve_role(role, role_map)
            if role is None:
                _finding(findings, "unresolved_structure_role", page=page)
                complete = False
            elif role not in STANDARD_ROLES:
                _finding(findings, "unmapped_structure_role", page=page)
                complete = False
        result["elements_checked"] += 1
        if role in ("/Figure", "/Formula"):
            key = "figures_checked" if role == "/Figure" else "formulas_checked"
            result[key] += 1
            # A replacement text is also useful to assistive technology. This is
            # a presence check, not an assessment of whether the text is accurate.
            if not (_text(value.get("/Alt")) or _text(value.get("/ActualText"))):
                result["missing_alternate_text"] += 1
                _finding(findings, "missing_alternate_text", page=page, role=role[1:],
                         element=result["elements_checked"])
        child = value.get("/K")
        if child is not None:
            stack.append((child, page, depth + 1))
    if not result["elements_checked"]:
        _finding(findings, "empty_structure_tree")
        complete = False
    result["complete"] = complete
    return result


def _forms(pdf, findings):
    result = {"widgets_checked": 0, "hidden_widgets_skipped": 0,
              "missing_labels": 0, "complete": True}
    acroform = pdf.Root.get("/AcroForm")
    if _dictionary(acroform) and acroform.get("/XFA") is not None:
        _finding(findings, "xfa_forms_not_checked")
        result["complete"] = False
    for number, page in enumerate(pdf.pages, 1):
        annots = page.obj.get("/Annots")
        if annots is None:
            continue
        if not isinstance(annots, pikepdf.Array):
            _finding(findings, "invalid_annotations", page=number)
            result["complete"] = False
            continue
        for index, widget in enumerate(annots, 1):
            if not _dictionary(widget):
                _finding(findings, "invalid_annotation", page=number, annotation=index)
                result["complete"] = False
                continue
            if _name(widget.get("/Subtype")) != "/Widget":
                continue
            flags = widget.get("/F", 0)
            if type(flags) is not int:
                _finding(findings, "invalid_widget_flags", page=number, annotation=index)
                result["complete"] = False
                continue
            if flags & (1 | 2 | 32):  # Invisible, Hidden, NoView
                result["hidden_widgets_skipped"] += 1
                continue
            # A point or line rectangle has no visible area. Reversed corners
            # still describe a rectangle; missing or malformed geometry keeps
            # the existing conservative label check.
            rect = widget.get("/Rect")
            if (isinstance(rect, pikepdf.Array) and len(rect) == 4
                    and all(type(coordinate) in (int, Decimal) for coordinate in rect)
                    and (rect[0] == rect[2] or rect[1] == rect[3])):
                continue
            result["widgets_checked"] += 1
            # A terminal field can be merged with the widget or stored in its
            # immediate parent. A group field's label does not name its children.
            field = widget if any(key in widget for key in ("/T", "/TU", "/FT")) else widget.get("/Parent")
            if not (_dictionary(field) and _text(field.get("/TU"))):
                result["missing_labels"] += 1
                _finding(findings, "missing_form_label", page=number, annotation=index)
    return result


def audit(pdf):
    findings = []
    title = _title(pdf, findings)
    language = _text(pdf.Root.get("/Lang"))
    if not language:
        _finding(findings, "missing_document_language")
    structure = _structure(pdf, findings)
    forms = _forms(pdf, findings)
    return {"pages": len(pdf.pages), "document": {"title_present": title is not None,
            "title_source": title, "language_present": language},
            "structure": structure, "forms": forms,
            "findings_count": len(findings), "findings": findings,
            "limitations": ["Checks metadata and existing structure tags only.",
                            "Does not verify reading order, all visual content, text equivalents, contrast or language accuracy.",
                            "Only visible page widgets and PDF 1.x role maps are checked.",
                            "This is not PDF/UA or WCAG certification."]}
