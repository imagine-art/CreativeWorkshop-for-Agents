"""Turn an SVG into a React component file (TSX or JSX), packed in a ZIP.

The SVG is cleaned up first, then read as XML and written out again as JSX: attributes get their
React spelling, inline styles become style objects, and text is escaped so that braces show as text.
"""
import json
import keyword
import os
import re
import unicodedata
import zipfile
from xml.dom import minidom
from xml.parsers.expat import ExpatError

import tinycss2
from scour import scour as scour_mod

SVG_NS = "http://www.w3.org/2000/svg"
XMLNS_NS = "http://www.w3.org/2000/xmlns/"
ZIP_TIME = (1980, 1, 1, 0, 0, 0)
CONTENT_HASH = re.compile(r"[0-9a-f]{64}")
MAX_BYTES = 20 * 1024 * 1024

# Attributes whose React spelling is not a simple camelCase of the SVG name.
RENAMED = {"class": "className", "for": "htmlFor"}
# SVG attributes written without a dash that React still spells in camelCase.
CAMEL_CASE = {
    "tabindex": "tabIndex", "crossorigin": "crossOrigin", "viewbox": "viewBox", "preserveaspectratio": "preserveAspectRatio",
    "attributename": "attributeName", "repeatcount": "repeatCount", "repeatdur": "repeatDur", "calcmode": "calcMode",
    "keypoints": "keyPoints", "keysplines": "keySplines", "keytimes": "keyTimes", "basefrequency": "baseFrequency",
    "numoctaves": "numOctaves", "stddeviation": "stdDeviation", "stitchtiles": "stitchTiles", "gradientunits": "gradientUnits",
    "gradienttransform": "gradientTransform", "spreadmethod": "spreadMethod", "patternunits": "patternUnits",
    "patterncontentunits": "patternContentUnits", "patterntransform": "patternTransform", "clippathunits": "clipPathUnits",
    "maskunits": "maskUnits", "maskcontentunits": "maskContentUnits", "markerunits": "markerUnits",
    "markerwidth": "markerWidth", "markerheight": "markerHeight", "refx": "refX", "refy": "refY",
    "primitiveunits": "primitiveUnits", "filterunits": "filterUnits", "startoffset": "startOffset",
    "textlength": "textLength", "lengthadjust": "lengthAdjust", "baseprofile": "baseProfile",
    "contentscripttype": "contentScriptType", "contentstyletype": "contentStyleType", "edgemode": "edgeMode",
    "kernelmatrix": "kernelMatrix", "kernelunitlength": "kernelUnitLength", "surfacescale": "surfaceScale",
    "specularconstant": "specularConstant", "specularexponent": "specularExponent", "diffuseconstant": "diffuseConstant",
    "pointsatx": "pointsAtX", "pointsaty": "pointsAtY", "pointsatz": "pointsAtZ", "limitingconeangle": "limitingConeAngle",
    "xchannelselector": "xChannelSelector", "ychannelselector": "yChannelSelector", "targetx": "targetX",
    "targety": "targetY", "pathlength": "pathLength", "requiredextensions": "requiredExtensions",
    "requiredfeatures": "requiredFeatures", "systemlanguage": "systemLanguage", "tablevalues": "tableValues",
    "glyphref": "glyphRef", "zoomandpan": "zoomAndPan", "allowreorder": "allowReorder", "autoreverse": "autoReverse",
}
PAINTS = {"fill", "stroke", "stop-color", "flood-color", "lighting-color", "color"}
KEEP_PAINTS = {"none", "transparent", "inherit", "currentcolor", "context-fill", "context-stroke"}
RESERVED = set(keyword.kwlist) | {
    "await", "break", "case", "catch", "class", "const", "continue", "debugger", "default", "delete", "do", "else",
    "enum", "export", "extends", "false", "finally", "for", "function", "if", "implements", "import", "in",
    "instanceof", "interface", "let", "new", "null", "package", "private", "protected", "public", "return", "static",
    "super", "switch", "this", "throw", "true", "try", "typeof", "var", "void", "while", "with", "yield", "eval",
    "arguments", "undefined", "React", "props",
}
IDENTIFIER = re.compile(r"[A-Za-z_$][\w$]*")
SCRIPT_URL = re.compile(r"^\s*(?:javascript|vbscript)\s*:", re.I)
DOCTYPE = re.compile(r"<!DOCTYPE[^\[>]*(\[[^\]]*\])?[^>]*>", re.I | re.S)


class ComponentError(ValueError):
    """A problem with the input or the settings, with a hint on how to fix it."""

    def __init__(self, message, fix):
        super().__init__(message)
        self.fix = fix


def component_name(requested, source_path):
    """A safe PascalCase name: from the setting, or else from the SVG file name."""
    stem = os.path.splitext(os.path.basename(source_path))[0]
    if CONTENT_HASH.fullmatch(stem):
        stem = ""               # the pipeline stores inputs under the hash of their content, not their file name
    raw = (requested or "").strip() or stem
    ascii_text = unicodedata.normalize("NFKD", raw).encode("ascii", "ignore").decode("ascii")
    words = [word for word in re.split(r"[^A-Za-z0-9]+", ascii_text) if word]
    name = "".join(word[0].upper() + word[1:] for word in words)
    if not name:
        if (requested or "").strip():
            raise ComponentError(f"the component name {raw!r} has no letters or digits that can be used in code",
                                 "give --component_name with English letters, such as ArrowLeft")
        name = "Icon"
    if name[0].isdigit():
        name = "Svg" + name
    if name in RESERVED or name.lower() in {word.lower() for word in RESERVED if word.islower()}:
        name += "Icon"
    return name


def attribute_name(attr):
    """The React spelling of one SVG attribute."""
    name = attr.name
    if attr.namespaceURI == XMLNS_NS:
        return "xmlns" if name == "xmlns" else "xmlns" + name.split(":", 1)[1].capitalize()
    if name.startswith(("data-", "aria-")):
        return name
    if ":" in name:
        prefix, local = name.split(":", 1)
        joined = prefix + local[0].upper() + local[1:]
        return attribute_name_plain(joined)
    return attribute_name_plain(name)


def attribute_name_plain(name):
    if name in RENAMED:
        return RENAMED[name]
    if name.lower() in CAMEL_CASE:
        return CAMEL_CASE[name.lower()]
    parts = name.split("-")
    return parts[0] + "".join(part[:1].upper() + part[1:] for part in parts[1:] if part)


def style_key(name):
    """The React spelling of one CSS property."""
    if name.startswith("--"):
        return name
    if name.startswith("-ms-"):
        name = "ms-" + name[4:]
    elif name.startswith("-"):
        name = name[1:]
        return name.split("-")[0].capitalize() + "".join(p.capitalize() for p in name.split("-")[1:] if p)
    parts = name.split("-")
    return parts[0] + "".join(part[:1].upper() + part[1:] for part in parts[1:] if part)


def js_string(text):
    return json.dumps(text, ensure_ascii=False)


def style_declares(css, prop):
    for declaration in tinycss2.parse_declaration_list(css, skip_comments=True, skip_whitespace=True):
        if declaration.type == "declaration" and declaration.lower_name == prop:
            return True
    return False


def style_object(css, current_color, typescript=False):
    """An inline style as a JSX object, such as style={{ strokeWidth: "2" }}."""
    entries = []
    for declaration in tinycss2.parse_declaration_list(css, skip_comments=True, skip_whitespace=True):
        if declaration.type != "declaration":
            continue
        value = tinycss2.serialize(declaration.value).strip()
        if declaration.important:
            value += " !important"
        if current_color and declaration.lower_name in PAINTS and paintable(value):
            value = "currentColor"
        key = style_key(declaration.name)
        entries.append(f"{key if IDENTIFIER.fullmatch(key) else js_string(key)}: {js_string(value)}")
    assertion = " as React.CSSProperties" if typescript else ""
    return "style={{" + ", ".join(entries) + "}" + assertion + "}"


def paintable(value):
    value = value.strip().lower()
    return bool(value) and value not in KEEP_PAINTS and not value.startswith(("url(", "var("))


def attribute_value(value):
    """A JSX attribute value: quoted when plain, otherwise a JavaScript string in braces."""
    if '"' in value or "{" in value or "}" in value or "\n" in value or "\\" in value or "&" in value:
        return "{" + js_string(value) + "}"
    return '"' + value + '"'


def text_expression(text):
    """Text inside JSX. Braces and angle brackets would be read as code, so such text goes in a string."""
    if any(char in text for char in "{}<>") or text != text.strip() or "\n" in text:
        return "{" + js_string(text) + "}"
    return text.replace("&", "&amp;") if "&" in text and not re.match(r"&(amp|lt|gt|quot|apos|#\d+|#x[0-9a-fA-F]+);", text) else text


class Writer:
    def __init__(self, current_color, size, typescript=False):
        self.current_color = current_color
        self.typescript = typescript
        self.size = size
        self.warnings = []

    def check_safe(self, node):
        local = (node.localName or node.nodeName).lower()
        if local in ("script", "handler"):
            raise ComponentError("this SVG contains a script, which must not end up inside a React component",
                                 "remove the <script> element from the SVG and run it again")
        for index in range(node.attributes.length if node.attributes else 0):
            attr = node.attributes.item(index)
            name = (attr.localName or attr.name).lower()
            if name.startswith("on") and len(name) > 2 and attr.namespaceURI in (None, SVG_NS):
                raise ComponentError(f"this SVG has an event handler ({attr.name}), which must not end up inside a React component",
                                     f"remove the {attr.name} attribute from the SVG and run it again")
            if name in ("href", "src") and SCRIPT_URL.match(attr.value):
                raise ComponentError("this SVG links to a script address (javascript:), which must not end up inside a React component",
                                     "remove the javascript: link from the SVG and run it again")

    def attributes(self, node, root):
        written = []
        has_size = {"width": False, "height": False}
        has_fill = False
        for index in range(node.attributes.length):
            attr = node.attributes.item(index)
            name = attribute_name(attr)
            value = attr.value
            if attr.name == "style":
                if root and style_declares(value, "fill"):
                    has_fill = True
                written.append(style_object(value, self.current_color, self.typescript))
                continue
            local = attr.localName or attr.name
            if root and local == "fill":
                has_fill = True
            if self.current_color and local in PAINTS and paintable(value):
                value = "currentColor"
            if root and attr.name in has_size:
                has_size[attr.name] = True
                if self.size:
                    value = format_size(self.size)
            written.append(f"{name}={attribute_value(value)}")
        if root and self.current_color and not has_fill:
            written.append('fill="currentColor"')
        if root and self.size:
            written.extend(f'{side}="{format_size(self.size)}"' for side, present in has_size.items() if not present)
        if root:
            written.append("{...props}")
        return written

    def children(self, node):
        """Rendered children, and whether they hold text that has to stay exactly as written."""
        kept, blank, words = [], [], False
        for child in node.childNodes:
            if child.nodeType in (child.COMMENT_NODE, child.PROCESSING_INSTRUCTION_NODE, child.DOCUMENT_TYPE_NODE):
                continue
            if child.nodeType in (child.TEXT_NODE, child.CDATA_SECTION_NODE):
                if not child.data.strip():
                    blank.append(child)
                else:
                    words = True
            kept.append(child)
        if not words:
            # White space that only lays the file out is dropped; a plain space between two elements is kept.
            kept = [child for child in kept if not (child in blank and ("\\n" in child.data or "\\t" in child.data))]
            kept = [child for index, child in enumerate(kept) if child not in blank or 0 < index < len(kept) - 1]
        inline = any(child.nodeType != child.ELEMENT_NODE for child in kept)
        return kept, inline

    def render(self, node, depth, root=False):
        pad = "  " * depth
        if node.nodeType in (node.TEXT_NODE, node.CDATA_SECTION_NODE):
            return text_expression(node.data)
        self.check_safe(node)
        tag = node.localName or node.nodeName
        if node.prefix and node.namespaceURI != SVG_NS:
            tag = node.nodeName
        kept, inline = self.children(node)
        attrs = self.attributes(node, root)
        opening = tag + "".join(" " + attr for attr in attrs)
        start = "" if depth == 0 else pad
        if tag == "style":
            css = "".join(child.data for child in node.childNodes
                          if child.nodeType in (child.TEXT_NODE, child.CDATA_SECTION_NODE)).strip()
            if css and self.current_color:
                css = recolor_css(css)
            return f"{start}<{opening}>{{{js_string(css)}}}</style>" if css else f"{start}<{opening} />"
        if not kept:
            return f"{start}<{opening} />"
        if inline:
            inner = "".join(self.render(child, 0) for child in kept)
            return f"{start}<{opening}>{inner}</{tag}>"
        lines = [f"{pad}<{opening}>"]
        lines.extend(self.render(child, depth + 1) for child in kept)
        lines.append(f"{pad}</{tag}>")
        return "\n".join(lines)


def format_size(size):
    return str(int(size)) if float(size).is_integer() else repr(float(size))


def recolor_css(css):
    """Paint declarations in a style sheet become currentColor, so the icon follows the text colour."""
    out = []
    for rule in tinycss2.parse_stylesheet(css, skip_comments=True, skip_whitespace=True):
        if rule.type == "qualified-rule":
            declarations = []
            for declaration in tinycss2.parse_declaration_list(rule.content, skip_comments=True, skip_whitespace=True):
                if declaration.type != "declaration":
                    continue
                value = tinycss2.serialize(declaration.value).strip()
                if declaration.lower_name in PAINTS and paintable(value):
                    value = "currentColor"
                declarations.append(f"{declaration.name}:{value}" + (" !important" if declaration.important else ""))
            out.append(tinycss2.serialize(rule.prelude).strip() + "{" + ";".join(declarations) + "}")
        else:
            out.append(tinycss2.serialize([rule]))
    return "".join(out)


def optimize(svg_text):
    """Clean the SVG with the optimizer, keeping ids, the width and height, and linked files as they are."""
    options = scour_mod.generateDefaultOptions()
    options.digits = 5
    options.strip_comments = True
    options.remove_metadata = True
    options.strip_ids = False
    options.shorten_ids = False
    options.enable_viewboxing = False
    options.embed_rasters = False
    options.indent_type = "none"
    options.newlines = False
    options.style_to_xml = False     # moving styles into attributes drops !important and some properties
    try:
        return scour_mod.scourString(svg_text, options=options)
    except Exception as exc:
        raise ComponentError(f"this SVG could not be read: {exc}",
                             "open the file in an SVG editor and export it again, or check that it is valid SVG") from exc


def parse(svg_text):
    svg_text = DOCTYPE.sub("", svg_text)
    try:
        document = minidom.parseString(svg_text.encode("utf-8"))
    except ExpatError as exc:
        raise ComponentError(f"this SVG could not be read: {exc}",
                             "open the file in an SVG editor and export it again, or check that it is valid SVG") from exc
    root = document.documentElement
    if root is None or (root.localName or root.nodeName) != "svg":
        raise ComponentError("this file is not an SVG: its main element is not <svg>",
                             "give an .svg file, or convert the drawing to SVG first")
    return root


def build(svg_text, name, typescript, current_color, size):
    root = parse(optimize(svg_text))
    writer = Writer(current_color, size, typescript)
    body = writer.render(root, 2, root=True)
    typed = ": React.SVGProps<SVGSVGElement>" if typescript else ""
    lines = [
        'import * as React from "react";',
        "",
        f"export function {name}(props{typed}) {{",
        "  return (",
        body,
        "  );",
        "}",
        "",
        f"export default {name};",
        "",
    ]
    return "\n".join(lines), writer.warnings


def write_zip(path, files):
    """Write files into a ZIP that is byte-for-byte the same on every run and every system."""
    with zipfile.ZipFile(path, "w") as archive:
        for name in sorted(files):
            entry = zipfile.ZipInfo(name, date_time=ZIP_TIME)
            entry.compress_type = zipfile.ZIP_DEFLATED
            entry.create_system = 3
            entry.external_attr = 0o644 << 16
            archive.writestr(entry, files[name])


def convert(source_path, svg_text, settings, out_dir):
    if len(svg_text.encode("utf-8")) > MAX_BYTES:
        raise ComponentError("this SVG is larger than 20 MB, too large to turn into a component",
                             "simplify the drawing or remove embedded photos first")
    if re.search(r"<!ENTITY", svg_text, re.I):
        raise ComponentError("this SVG declares XML entities, which are not allowed here",
                             "export the SVG again without custom entities")
    try:
        original = minidom.parseString(DOCTYPE.sub("", svg_text).encode("utf-8"))
    except ExpatError as exc:
        raise ComponentError(f"this file is not a readable SVG: {exc}",
                             "give a valid .svg file, or export it again from the editor") from exc
    root = original.documentElement
    if root is None or (root.localName or root.nodeName) != "svg" or root.namespaceURI not in (None, SVG_NS):
        raise ComponentError("this file is not an SVG: its main element is not <svg>",
                             "give an .svg file, or convert the drawing to SVG first")
    typescript = bool(settings.get("typescript", True))
    name = component_name(settings.get("component_name", ""), source_path)
    code, warnings = build(svg_text, name, typescript, bool(settings.get("current_color", False)),
                           float(settings.get("size", 0) or 0))
    file_name = name + (".tsx" if typescript else ".jsx")
    out = os.path.join(out_dir, "react-component.zip")
    write_zip(out, {file_name: code.encode("utf-8")})
    props = {"component": name, "file": file_name, "language": "tsx" if typescript else "jsx",
             "bytes": os.path.getsize(out)}
    if warnings:
        props["warnings"] = warnings
    return {"outputs": {"archive": {"path": out, "format": "zip", "props": props}}}
