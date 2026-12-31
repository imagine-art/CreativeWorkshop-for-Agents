"""SVG specification, reference, geometry, portability, and security validator."""
import math
import re
import xml.etree.ElementTree as ET

import tinycss2

SVG_NS = "http://www.w3.org/2000/svg"
XLINK_NS = "http://www.w3.org/1999/xlink"

_NUM_RE = re.compile(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?")
_FLAG_RE = re.compile(r"[01]")
_SEPARATOR_RE = re.compile(r"[\s,]*")
_URL_REF_RE = re.compile(r"url\(\s*['\"]?#([^)'\"\s]+)['\"]?\s*\)")
_TRANSFORM_FUNC_RE = re.compile(r"([a-zA-Z]+)\s*\(([^)]*)\)")
_PATH_CMD_PARAMS = {
    "M": 2, "m": 2,
    "L": 2, "l": 2,
    "H": 1, "h": 1,
    "V": 1, "v": 1,
    "C": 6, "c": 6,
    "S": 4, "s": 4,
    "Q": 4, "q": 4,
    "T": 2, "t": 2,
    "A": 7, "a": 7,
    "Z": 0, "z": 0,
}
_VALID_TRANSFORMS = {
    "matrix": (6, 6),
    "translate": (1, 2),
    "scale": (1, 2),
    "rotate": (1, 3),
    "skewX": (1, 1),
    "skewY": (1, 1),
}
_REF_ATTRS = ("fill", "stroke", "clip-path", "mask", "filter", "marker-start", "marker-mid", "marker-end", "style")
_LENGTH_RE = re.compile(r"^\s*([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)\s*(%|px|pt|pc|mm|cm|in|em|ex|rem)?\s*$")


def _local(tag):
    if tag.startswith("{") and "}" in tag:
        return tag.split("}", 1)[1]
    return tag


def _ns(tag):
    if tag.startswith("{") and "}" in tag:
        return tag[1:].split("}", 1)[0]
    return ""


def _parse_length(raw):
    m = _LENGTH_RE.match(raw or "")
    if not m:
        return None
    val = float(m.group(1))
    if not math.isfinite(val):
        return None
    return val


def _check_path_data(d_text):
    """Validate SVG path command letters and parameter counts."""
    text = (d_text or "").strip()
    if not text:
        return None
    if text[0] not in "Mm":
        return f"path data must start with M or m, got {text[0]!r}"
    pos = 0
    while pos < len(text):
        cmd = text[pos]
        if cmd not in _PATH_CMD_PARAMS:
            kind = "unknown path command" if cmd.isalpha() else "path data contains unexpected characters:"
            return f"{kind} {cmd!r}"
        need = _PATH_CMD_PARAMS[cmd]
        nums = 0
        pos = _SEPARATOR_RE.match(text, pos + 1).end()
        while pos < len(text) and not text[pos].isalpha():
            # The two arc flags are one digit each and may touch the next number, as in "a1 1 0 01.5.5".
            flag = cmd in "Aa" and nums % 7 in (3, 4)
            found = (_FLAG_RE if flag else _NUM_RE).match(text, pos)
            if not found:
                if flag:
                    return f"path command {cmd!r} needs arc flags of 0 or 1, got {text[pos]!r}"
                return f"path data contains unexpected characters: {text[pos:pos + 10]!r}"
            nums += 1
            pos = _SEPARATOR_RE.match(text, found.end()).end()
        if need == 0:
            if nums > 0:
                return f"path command {cmd!r} takes no parameters, got {nums}"
        elif nums == 0 or nums % need != 0:
            return f"path command {cmd!r} expects a multiple of {need} numbers, got {nums}"
    return None


def _check_transform(raw):
    text = (raw or "").strip()
    if not text:
        return None
    if text.count("(") != text.count(")"):
        return "unbalanced parentheses in transform"
    pos = 0
    for m in _TRANSFORM_FUNC_RE.finditer(text):
        gap = text[pos:m.start()].strip(" ,\t\n\r")
        if gap:
            return f"unexpected token {gap!r} in transform"
        fn = m.group(1)
        if fn not in _VALID_TRANSFORMS:
            return f"unknown transform function {fn!r}"
        nums = _NUM_RE.findall(m.group(2))
        lo, hi = _VALID_TRANSFORMS[fn]
        if not (lo <= len(nums) <= hi):
            return f"transform {fn}() expects {lo} to {hi} numbers, got {len(nums)}"
        pos = m.end()
    tail = text[pos:].strip(" ,\t\n\r")
    if tail:
        return f"trailing invalid syntax {tail!r} in transform"
    return None


def validate_svg(svg_text, *, strict=False, check_security=True, max_issues=100):
    """Validate an SVG string and return a structured report dictionary."""
    if not isinstance(max_issues, int) or isinstance(max_issues, bool) or not (1 <= max_issues <= 500):
        raise ValueError("max_issues must be an integer from 1 to 500")

    issues = []

    def add(severity, code, message, element="svg"):
        issues.append({"severity": severity, "code": code, "element": element, "message": message})

    try:
        root = ET.fromstring(svg_text)
    except ET.ParseError as exc:
        line, col = exc.position if hasattr(exc, "position") and exc.position else (None, None)
        loc = f"line {line}, column {col}" if line is not None else "document"
        add("error", "svg.xml-parse-error", f"Malformed XML at {loc}: {exc}", element="document")
        return _finalize(issues, strict=strict, max_issues=max_issues, elements=0, ids=0)

    root_tag = _local(root.tag)
    root_ns = _ns(root.tag)
    if root_tag != "svg":
        add("error", "svg.invalid-root", f"Root element must be <svg>, got <{root_tag}>", element=root_tag)
    if root_ns and root_ns != SVG_NS:
        add("error", "svg.invalid-namespace", f"Unexpected root namespace {root_ns!r}; expected {SVG_NS!r}", element=root_tag)
    elif not root_ns:
        add("warning", "svg.missing-namespace", f"Root <svg> is missing xmlns={SVG_NS!r}", element=root_tag)

    # Check viewBox and dimensions
    vb_raw = root.get("viewBox")
    w_raw = root.get("width")
    h_raw = root.get("height")
    if vb_raw is None and (w_raw is None or h_raw is None):
        add("warning", "svg.missing-dimensions", "Root <svg> has no viewBox and is missing width or height", element="svg")
    if vb_raw is not None:
        parts = _NUM_RE.findall(vb_raw)
        extra = re.sub(r"[0-9.+\-,eE\s]", "", vb_raw)
        if extra or len(parts) != 4:
            add("error", "svg.invalid-viewbox", f"viewBox must have 4 finite numbers, got {vb_raw!r}", element="svg")
        else:
            vals = [float(p) for p in parts]
            if not all(math.isfinite(v) for v in vals) or vals[2] <= 0 or vals[3] <= 0:
                add("error", "svg.invalid-viewbox", f"viewBox width and height must be positive, got {vb_raw!r}", element="svg")
    for dim_name, dim_raw in (("width", w_raw), ("height", h_raw)):
        if dim_raw is not None:
            val = _parse_length(dim_raw)
            if val is None or val <= 0:
                add("error", "svg.invalid-dimension", f"Root {dim_name} must be a positive length, got {dim_raw!r}", element="svg")

    # First pass: collect IDs and count elements
    seen_ids = set()
    element_count = 0
    for elem in root.iter():
        element_count += 1
        tag = _local(elem.tag)
        eid = elem.get("id")
        if eid is not None:
            if not eid.strip():
                add("error", "svg.empty-id", "Element has an empty id attribute", element=tag)
            elif eid in seen_ids:
                add("error", "svg.duplicate-id", f"Duplicate id {eid!r}", element=tag)
            else:
                seen_ids.add(eid)

    # Second pass: validate references, geometry, styles, portability, security
    for elem in root.iter():
        tag = _local(elem.tag)

        # Security checks
        if check_security:
            if tag == "script":
                add("error", "svg.inline-script", "Inline <script> element is disallowed for safe SVG portability", element=tag)
            for attr, val in elem.attrib.items():
                attr_local = _local(attr).lower()
                if attr_local.startswith("on") and len(attr_local) > 2:
                    add("error", "svg.event-handler", f"Inline event handler attribute {attr_local!r} is disallowed", element=tag)
                if attr_local in ("href", "src") and (val or "").strip().lower().startswith("javascript:"):
                    add("error", "svg.javascript-url", f"Unsafe javascript: URL in {attr_local!r}", element=tag)

        # Internal url(#id) references
        for attr in _REF_ATTRS:
            val = elem.get(attr)
            if val:
                for ref in _URL_REF_RE.findall(val):
                    if ref not in seen_ids:
                        add("error", "svg.broken-reference", f"Attribute {attr!r} references missing id #{ref}", element=tag)

        # href / xlink:href references
        href = elem.get("href") or elem.get(f"{{{XLINK_NS}}}href")
        if href is not None:
            stripped = href.strip()
            if stripped.startswith("#"):
                target = stripped[1:]
                if target and target not in seen_ids:
                    add("error", "svg.broken-reference", f"href references missing id #{target}", element=tag)
            elif stripped.startswith(("http://", "https://")):
                add("warning", "svg.external-reference", f"External URL reference {stripped[:80]!r} may fail offline", element=tag)

        # Path syntax
        if tag == "path":
            d_err = _check_path_data(elem.get("d"))
            if d_err:
                add("error", "svg.invalid-path", d_err, element=tag)

        # Transform syntax
        tr = elem.get("transform")
        if tr:
            tr_err = _check_transform(tr)
            if tr_err:
                add("error", "svg.invalid-transform", tr_err, element=tag)

        # Style CSS syntax via tinycss2
        style_val = elem.get("style")
        if style_val:
            decls = tinycss2.parse_declaration_list(style_val, skip_whitespace=True, skip_comments=True)
            for item in decls:
                if item.type == "error":
                    add("error", "svg.invalid-style", f"Malformed CSS in style attribute: {item.message}", element=tag)

        # Portability warnings
        if tag == "foreignObject":
            add("warning", "svg.foreign-object", "<foreignObject> is not supported by many SVG renderers", element=tag)

    return _finalize(issues, strict=strict, max_issues=max_issues, elements=element_count, ids=len(seen_ids))


def _finalize(issues, *, strict, max_issues, elements, ids):
    error_count = sum(1 for item in issues if item["severity"] == "error")
    warning_count = sum(1 for item in issues if item["severity"] == "warning")
    valid = (error_count == 0 and warning_count == 0) if strict else (error_count == 0)
    truncated = len(issues) > max_issues
    return {
        "valid": valid,
        "strict": bool(strict),
        "error_count": error_count,
        "warning_count": warning_count,
        "element_count": elements,
        "id_count": ids,
        "truncated": truncated,
        "issues": issues[:max_issues],
    }
