"""skia-pathops provider: path booleans and stroke outlines for SVG."""
import json
import os
import sys
import math
import re
import xml.etree.ElementTree as ET
from xml.sax.saxutils import quoteattr

import pathops
from fontTools.misc.transform import Identity
from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.pens.transformPen import TransformPen
from fontTools.svgLib.path import SVGPath

PROVIDER = "skia-pathops"


SHAPES = {"path", "rect", "circle", "ellipse", "line", "polyline", "polygon"}
HIDDEN = {"defs", "clipPath", "mask", "pattern", "marker", "symbol", "metadata", "title", "desc", "style"}
UNSUPPORTED = {"text", "use", "image", "foreignObject"}
OPS = {"union": pathops.PathOp.UNION, "subtract": pathops.PathOp.DIFFERENCE,
       "intersect": pathops.PathOp.INTERSECTION, "exclude": pathops.PathOp.XOR}


def _transform(text):
    """The matrix of an SVG transform attribute."""
    matrix = Identity
    for name, args in re.findall(r"(\w+)\s*\(([^)]*)\)", text or ""):
        n = [float(v) for v in re.split(r"[\s,]+", args.strip())]
        if name == "matrix":
            matrix = matrix.transform(n)
        elif name == "translate":
            matrix = matrix.translate(n[0], n[1] if len(n) > 1 else 0)
        elif name == "scale":
            matrix = matrix.scale(n[0], n[1] if len(n) > 1 else n[0])
        elif name == "rotate":
            cx, cy = n[1:3] if len(n) == 3 else (0, 0)
            matrix = matrix.translate(cx, cy).rotate(math.radians(n[0])).translate(-cx, -cy)
        elif name == "skewX":
            matrix = matrix.skew(math.radians(n[0]), 0)
        elif name == "skewY":
            matrix = matrix.skew(0, math.radians(n[0]))
        else:
            raise ValueError(f"unknown transform {name}")
    return matrix


def _style(el, name, inherited):
    found = re.search(rf"(?:^|;)\s*{name}\s*:\s*([^;]+)", el.get("style", ""))
    return found[1].strip() if found else el.get(name, inherited)


def _shapes(file, filled_only):
    """Yield (path, root) for every drawn shape, with group transforms applied."""
    root = ET.parse(file).getroot()

    def walk(el, matrix, fill, rule):
        tag = el.tag.split("}")[-1]
        if tag in HIDDEN or _style(el, "display", "") == "none":
            return
        if tag in UNSUPPORTED:
            raise ValueError(f"<{tag}> is not supported: convert it to paths first")
        matrix = matrix.transform(_transform(el.get("transform")))
        fill, rule = _style(el, "fill", fill), _style(el, "fill-rule", rule)
        if tag not in SHAPES:
            for child in el:
                yield from walk(child, matrix, fill, rule)
            return
        if filled_only and fill == "none":
            return
        one = ET.Element("svg")
        copy = ET.SubElement(one, tag, {k: v for k, v in el.attrib.items() if k != "transform"})
        copy.tail = None
        path = pathops.Path(fillType=pathops.FillType.EVEN_ODD if rule == "evenodd" else pathops.FillType.WINDING)
        SVGPath.fromstring(ET.tostring(one)).draw(TransformPen(path.getPen(), matrix))
        yield path

    return root, walk(root, Identity, "", "")


def _merged(file):
    root, shapes = _shapes(file, filled_only=True)
    whole = pathops.Path()
    for path in shapes:
        path.simplify()
        whole = pathops.op(whole, path, pathops.PathOp.UNION)
    return root, whole


def _write(path, root, color, out_dir):
    path.convertConicsToQuads()
    pen = SVGPathPen(None)
    path.draw(pen)
    d = pen.getCommands()
    if not d:
        raise ValueError("the result is empty")
    size = "".join(f" {k}={quoteattr(root.get(k))}" for k in ("viewBox", "width", "height") if root.get(k))
    out = os.path.join(out_dir, "path.svg")
    with open(out, "w", encoding="utf-8") as f:
        f.write(f'<svg xmlns="http://www.w3.org/2000/svg"{size}><path fill={quoteattr(color)} d="{d}"/></svg>\n')
    return {"vector": {"path": out, "format": "svg", "props": {"bytes": os.path.getsize(out)}}}


def boolean(inputs, s, out_dir):
    root, first = _merged(inputs["vector"]["path"])
    _, second = _merged(inputs["other"]["path"])
    result = pathops.op(first, second, OPS[s.get("operation", "union")])
    return _write(result, root, s.get("color", "#000000"), out_dir)


def stroke_to_path(inputs, s, out_dir):
    root, shapes = _shapes(inputs["vector"]["path"], filled_only=False)
    whole = pathops.Path()
    for path in shapes:
        path.stroke(float(s.get("width", 4)), pathops.LineCap.BUTT_CAP, pathops.LineJoin.MITER_JOIN, 4)
        path.convertConicsToQuads()
        path.simplify()
        whole = pathops.op(whole, path, pathops.PathOp.UNION)
    return _write(whole, root, s.get("color", "#000000"), out_dir)


HANDLERS = {
    "vector.path.boolean": boolean,
    "vector.path.stroke-to-path": stroke_to_path,
}


def invoke(params):
    cap = params["capability"].split("@")[0]
    if cap not in HANDLERS:
        raise LookupError(cap)
    return {"outputs": HANDLERS[cap](params["inputs"], params.get("settings") or {}, params["output_dir"])}


def describe(_params):
    return {"provider": PROVIDER, "upstream_version": pathops.__version__,
            "bindings": [f"{k}@1" for k in HANDLERS]}


METHODS = {"describe": describe, "invoke": invoke}


def _error(request_id, code, message, fix):
    return {"jsonrpc": "2.0", "id": request_id,
            "error": {"code": -32000, "message": message,
                      "data": {"code": code, "message": message, "fix": fix}}}


def main():
    for line in sys.stdin:
        if not line.strip():
            continue
        req = json.loads(line)
        rid = req.get("id")
        method = METHODS.get(req.get("method"))
        try:
            if method is None:
                resp = _error(rid, "protocol.unknown-method", "unknown method", "use describe or invoke")
            else:
                resp = {"jsonrpc": "2.0", "id": rid, "result": method(req.get("params") or {})}
        except LookupError as exc:
            resp = _error(rid, "provider.unsupported", f"skia-pathops does not implement {exc}", "check machine.yaml bindings")
        except Exception as exc:
            resp = _error(rid, "provider.failed", f"{type(exc).__name__}: {exc}", "check the SVG and flatten text or clones")
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
