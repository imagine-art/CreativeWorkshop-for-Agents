"""ezdxf provider: speaks provider-protocol@1 and turns SVG drawings into files for cutting and embroidery machines."""
import json
import os
import sys

os.environ["XDG_CACHE_HOME"] = os.path.join(sys.prefix, "cache")      # ezdxf would write to the home folder
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))       # tools run isolated: name our own folder

import ezdxf  # noqa: E402
import numpy as np  # noqa: E402
from ezdxf import colors as dxf_colors  # noqa: E402
from ezdxf import units as dxf_units  # noqa: E402

import artwork  # noqa: E402
import cut  # noqa: E402
import dxf_to_svg  # noqa: E402
import embroidery  # noqa: E402

PROVIDER = "ezdxf"
NOTHING = "this SVG shows no shapes or lines that are large enough to cut"
ezdxf.options.write_fixed_meta_data_for_testing = True               # no dates or random ids: same input, same file


def _bounds(cuts):
    corners = np.vstack([c.points for c in cuts])
    return corners.min(axis=0), corners.max(axis=0)


def _layer_names(layers):
    """{layer: a name every CAD program accepts}, without making two layers one."""
    names, taken = {}, {"0", "defpoints"}
    for layer in layers:
        plain = "".join("_" if c in '<>/\\":;?*|=`,' or ord(c) < 32 else c for c in layer).strip()[:200] or "layer"
        name, n = plain, 1
        while name.lower() in taken:
            n += 1
            name = f"{plain} {n}"
        taken.add(name.lower())
        names[layer] = name
    return names


def _layer_colors(colors):
    """{layer: number in the fixed DXF palette}. Cutting programs tell layers apart by it, so each gets its own."""
    palette = {number: np.array(dxf_colors.aci2rgb(number)) for number in range(1, 256)}
    palette[7] = np.zeros(3)            # shown black on white paper and white on a black screen
    free, chosen = dict(palette), {}
    for layer, color in colors.items():
        free = free or dict(palette)
        chosen[layer] = min(free, key=lambda number: (((free[number] - color) ** 2).sum(), number))
        del free[chosen[layer]]
    return chosen


def _artwork_cuts(inp, out_dir, s, fine):
    """The cuts in millimetres with y up, the layer colours, and what to tell the person."""
    root, names = artwork.simplify(inp, out_dir), artwork.labels(inp)
    mode, wanted = s.get("layers", "color"), float(s.get("width", 0))

    def read(scale):
        drawing = artwork.Drawing(root, names, scale, fine)
        if s.get("cut", "along-lines") == "around-shapes":
            cuts, colors, faint = cut.around_shapes(drawing.shapes, mode, fine)
            if faint:
                drawing.notes.append("Shapes that are mostly see-through were left out")
        else:
            cuts, colors, dots = cut.along_lines(drawing.shapes, mode, fine)
            if dots:
                drawing.notes.append(f"{dots} {'dot' if dots == 1 else 'dots'} without length left out. "
                                     "Draw them as circles, or cut around-shapes")
        if not cuts:
            raise ValueError(NOTHING + "".join(f". {n}" for n in drawing.notes))
        return drawing, cuts, colors

    scale = artwork.MM
    drawing, cuts, colors = read(scale)
    if wanted:
        for _ in range(2):              # curves are measured finer once the size is about right
            low, high = _bounds(cuts)
            if high[0] - low[0] <= 0:
                raise ValueError("width cannot be used on an upright line. Set width to 0")
            ratio = wanted / (high[0] - low[0])
            if abs(ratio - 1) < 1e-4:
                break
            scale *= ratio
            drawing, cuts, colors = read(scale)
        low, high = _bounds(cuts)
        for c in cuts:
            c.points = c.points * wanted / (high[0] - low[0])
    notes = drawing.notes
    low, high = _bounds(cuts)
    if (low < -0.01).any() or (high > drawing.page + 0.01).any():
        notes.append("Part of the drawing lies outside the page and was kept")
    for c in cuts:
        c.points = c.points * (1, -1)
    return cuts, colors, notes


def convert_dxf(inp, s, out_dir):
    accuracy, kerf = float(s.get("accuracy", 0.02)), float(s.get("kerf", 0))
    fine = accuracy / 4                 # the rest is left for fitting the arcs
    cuts, colors, notes = _artwork_cuts(inp, out_dir, s, fine)
    cuts, repeats = cut.drop_repeats(cuts, accuracy)        # before joining, or a line would be joined to its copy
    cuts, more = cut.drop_repeats(cut.connect(cuts), accuracy)
    repeats += more
    if repeats:
        notes.append(f"{repeats} {'line was' if repeats == 1 else 'lines were'} drawn twice and will be cut once")
    if not cuts:
        raise ValueError(NOTHING)
    low, high = _bounds(cuts)
    size = high - low
    if kerf:
        cuts, remarks = cut.widen(cuts, kerf)
        notes += remarks
        if not cuts:
            raise ValueError("every shape is narrower than the kerf")
    corner = _bounds(cuts)[0]
    pieces = []
    for c in cut.ordered(cuts):
        fitted = cut.fit(c.points - corner, c.closed, accuracy / 2, s.get("curves", "arcs") == "arcs")
        if fitted:
            pieces.append((c, fitted))
    if not pieces:
        raise ValueError(NOTHING)

    inch = s.get("units", "mm") == "inch"
    unit = 1 / 25.4 if inch else 1.0
    doc = ezdxf.new("R2000", units=dxf_units.IN if inch else dxf_units.MM)
    doc.header["$MEASUREMENT"] = 0 if inch else 1
    used = [layer for layer in colors if any(c.layer == layer for c, _ in pieces)]
    names, numbers = _layer_names(used), _layer_colors({layer: colors[layer] for layer in used})
    for layer in used:
        doc.layers.add(names[layer], color=numbers[layer])
    page = doc.modelspace()
    counts, length = dict.fromkeys(used, 0), 0.0
    for c, (kind, *shape) in pieces:
        look = {"layer": names[c.layer]}
        if kind == "circle":
            center, radius = shape
            page.add_circle(tuple(center * unit), radius * unit, dxfattribs=look)
        else:
            page.add_lwpolyline([(x * unit, y * unit, bulge) for x, y, bulge in shape[0]], format="xyb",
                                close=c.closed, dxfattribs=look)
        counts[c.layer] += 1
        length += cut._length(c.points)
    extent = _bounds(cuts)[1] - corner
    low_corner, high_corner = (0.0, 0.0, 0.0), (*(float(v) * unit for v in extent), 0.0)
    doc.header["$EXTMIN"], doc.header["$EXTMAX"] = low_corner, high_corner
    page.dxf.extmin, page.dxf.extmax = low_corner, high_corner
    doc.set_modelspace_vport(height=max(high_corner[1], high_corner[0] / 1.5, 1e-3) * 1.1,
                             center=(high_corner[0] / 2, high_corner[1] / 2))
    path = os.path.join(out_dir, "drawing.dxf")
    doc.saveas(path)

    loose = sum(not c.closed for c, _ in pieces)
    props = {"width_mm": round(float(size[0]), 3), "height_mm": round(float(size[1]), 3), "units": "inch" if inch else "mm",
             "layers": [{"name": names[layer], "color": "#{:02x}{:02x}{:02x}".format(*colors[layer]), "cuts": counts[layer]}
                        for layer in used],
             "closed_cuts": len(pieces) - loose, "open_cuts": loose, "cut_length_mm": round(length, 1),
             "format": "dxf", "bytes": os.path.getsize(path)}
    if notes:
        props["warnings"] = notes
    return {"drawing": {"path": path, "format": "dxf", "props": props}}


HANDLERS = {
    "drawing.convert.svg": ("drawing", dxf_to_svg.convert),
    "vector.convert.dxf": ("vector", convert_dxf),
    "vector.convert.embroidery": ("vector", embroidery.convert),
}


class Unsupported(Exception):
    pass


def invoke(params):
    cap = params["capability"].split("@")[0]
    if cap not in HANDLERS:
        raise Unsupported(cap)
    input_key, fn = HANDLERS[cap]
    return {"outputs": fn(params["inputs"][input_key]["path"],
                          params.get("settings") or {}, params["output_dir"])}


def describe(_params):
    return {"provider": PROVIDER, "upstream_version": ezdxf.__version__, "bindings": [f"{k}@1" for k in HANDLERS]}


METHODS = {"describe": describe, "invoke": invoke}


def _error(request_id, code, message, fix):
    return {"jsonrpc": "2.0", "id": request_id,
            "error": {"code": -32000, "message": message,
                      "data": {"code": code, "message": message, "fix": fix}}}


def main():
    for line in sys.stdin:
        if not line.strip():
            continue
        rid = None
        try:
            req = json.loads(line)
            if not isinstance(req, dict) or not isinstance(req.get("method"), str):
                raise ValueError("expected a request object with a method")
            rid = req.get("id")
            method = METHODS.get(req["method"])
            if method is None:
                resp = _error(rid, "protocol.unknown-method", f"unknown method {req.get('method')!r}", "use describe or invoke")
            else:
                resp = {"jsonrpc": "2.0", "id": rid, "result": method(req.get("params") or {})}
        except Unsupported as exc:
            resp = _error(rid, "provider.unsupported", f"ezdxf does not implement {exc}", "check machine.yaml bindings")
        except Exception as exc:
            resp = _error(rid, "provider.failed", f"{type(exc).__name__}: {exc}", "check that the input is a valid SVG or DXF drawing with visible geometry")
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
