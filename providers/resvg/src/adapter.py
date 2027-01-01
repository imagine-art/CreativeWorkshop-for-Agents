"""resvg provider: speaks provider-protocol@1 for SVG rasterization, path normalization, text outlining, and EPS and EMF files."""
import base64
import codecs
import contextlib
import gzip
import io
import json
import os
import posixpath
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
import zlib
from pathlib import Path
from urllib.parse import unquote, urlsplit

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))       # tools run isolated: name our own folder

import resvg_py  # noqa: E402
from PIL import ExifTags, Image, ImageCms, ImageOps  # noqa: E402

import artwork  # noqa: E402
import emf  # noqa: E402
import eps  # noqa: E402

PROVIDER = "resvg"
MAX_PIXELS = 32768 * 32768  # 4 GiB of RGBA
MAX_SVG_BYTES = 256 * 1024 * 1024  # of a compressed SVG, once unpacked
SVG_NS = "http://www.w3.org/2000/svg"
XLINK_NS = "http://www.w3.org/1999/xlink"


def _png_size(data):
    return struct.unpack(">II", data[16:24])


def _usvg_bin():
    name = "usvg.exe" if os.name == "nt" else "usvg"
    bin_dir = os.environ.get("CW_BIN_DIR") or os.path.join(os.path.dirname(os.path.dirname(sys.executable)), "bin")
    exe = os.path.join(bin_dir, name)
    if not os.path.isfile(exe):
        exe = shutil.which(name) or exe
    return exe


def _run_usvg(args):
    proc = subprocess.run([_usvg_bin()] + args, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        msg = (proc.stderr or proc.stdout).strip()
        raise RuntimeError(f"usvg failed (exit {proc.returncode}): {msg[-400:]}")
    return proc


# usvg knows only the first of each. The others look like it, or come with Linux systems.
GENERIC_FONTS = {
    "serif": ("Times New Roman", "Liberation Serif", "Tinos", "Times", "Noto Serif", "DejaVu Serif", "FreeSerif"),
    "sans-serif": ("Arial", "Liberation Sans", "Arimo", "Helvetica", "Noto Sans", "DejaVu Sans", "FreeSans"),
    "monospace": ("Courier New", "Liberation Mono", "Cousine", "Menlo", "Noto Sans Mono", "DejaVu Sans Mono", "FreeMono"),
}


def _resources(inp):
    return ["--resources-dir", os.path.dirname(os.path.abspath(inp))]


def _outline_text(inp, out, args, default_font="serif"):
    """Turn the text into shapes. usvg drops text whose font is not installed, so give it one that is."""
    # usvg takes the serif font for any other that is missing, without a word. An impossible name makes it tell.
    default = "?" if default_font in GENERIC_FONTS else default_font
    proc = _run_usvg(["--font-family", default, "--serif-family", "?", *args, inp, out])
    missing = list(dict.fromkeys(re.findall(r"No match for '(.*)' font-family", proc.stderr)))
    if not missing:
        return []
    listed = _run_usvg(["--list-fonts", inp, out]).stdout
    installed = dict.fromkeys(re.findall(r"'([^']+) \([^()']*\)'", listed))
    if not installed:
        raise ValueError("this SVG has text, but no font is installed on this computer to draw it with")
    fonts = {kind: next((name for name in names if name in installed), None) for kind, names in GENERIC_FONTS.items()}
    fonts["serif"] = fonts["serif"] or fonts["sans-serif"] or next(iter(installed))
    for kind, name in fonts.items():
        args = [*args, f"--{kind}-family", name or fonts["serif"]]
    _run_usvg(["--font-family", fonts.get(default_font) or default_font, *args, inp, out])
    # A kind of font, such as serif, has no quotes. Any font of that kind will do.
    return [f"Font not installed, another one is used: {names}" for names in missing if '"' in names and names != '"?"']


def _check_size(inp, width, height, zoom, out_dir):
    """Refuse a render too large for memory: the system kills the process without a message."""
    probe = os.path.join(out_dir, "probe.svg")
    _run_usvg([inp, probe])  # resolves units and viewBox into a plain pixel size
    with open(probe, encoding="utf-8") as f:
        root = re.search(r'<svg width="([^"]+)" height="([^"]+)"', f.read(4096))
    os.remove(probe)
    w, h = float(root[1]), float(root[2])
    if width and height:
        w, h = width, height
    elif width:
        w, h = width, width * h / w
    elif height:
        w, h = height * w / h, height
    else:
        w, h = w * zoom, h * zoom
    if w * h > MAX_PIXELS:
        raise ValueError(f"output of {w:.0f}x{h:.0f} pixels is too large to render; lower zoom, width or height")


def _read_svg(path):
    """The drawing as the renderer will understand it. It also unpacks a gzipped file, whatever its name."""
    try:
        with open(path, "rb") as f:
            data = f.read()
        if data.startswith(b"\x1f\x8b"):
            with gzip.GzipFile(fileobj=io.BytesIO(data)) as packed:
                data = packed.read(MAX_SVG_BYTES + 1)
            if len(data) > MAX_SVG_BYTES:
                raise ValueError("it is too large once unpacked")
        data.decode("utf-8")
        return ET.fromstring(data)
    except UnicodeDecodeError:
        raise ValueError("the SVG could not be read: it is not valid UTF-8") from None
    except (ET.ParseError, EOFError, LookupError, OSError, ValueError, zlib.error) as exc:
        raise ValueError(f"the SVG could not be read: {exc}") from None


def _leads_outside(link, folder):
    """Whether a link reaches past the SVG's own folder. Judged by name first, as only looking at a network path contacts it."""
    path = posixpath.normpath(link.replace("\\", "/"))
    if path.startswith("/") or path.split("/")[0] == ".." or ":" in path:
        return True
    try:
        return not (folder / link).resolve().is_relative_to(folder)     # a symlink that leads out
    except (OSError, RuntimeError, ValueError):
        return True


def _picture_links(root):
    """(element, attribute, link) for every picture in the drawing that has a file or data of its own."""
    for elem in root.iter():
        if not isinstance(elem.tag, str) or elem.tag.rpartition("}")[2] not in ("image", "feImage"):
            continue
        for key in ("href", f"{{{XLINK_NS}}}href"):
            link = elem.get(key, "").strip()
            if link and not link.startswith("#"):
                yield elem, key, link


def _write_copy(root, folder):
    ET.register_namespace("", SVG_NS)
    ET.register_namespace("xlink", XLINK_NS)
    copy = os.path.join(folder, "copy.svg")
    ET.ElementTree(root).write(copy, encoding="utf-8", xml_declaration=True)
    return copy


@contextlib.contextmanager
def _contained(svg_path, out_dir, base_dir=None):
    """An SVG that only shows pictures from its own folder, and a warning for each one that was left out.

    The renderer follows any path in the file, so a drawing from a stranger could copy a private picture into the result.
    """
    folder = (base_dir or Path(svg_path).parent).resolve()
    root, dropped = _read_svg(svg_path), []
    for elem, key, link in _picture_links(root):
        if link[:5].lower() != "data:" and _leads_outside(link, folder):
            del elem.attrib[key]
            dropped.append(link)
    if not dropped:
        yield svg_path, []
        return
    with tempfile.TemporaryDirectory(dir=out_dir) as work:
        # Web addresses were never drawn, so nothing changed for them.
        local = [link for link in dict.fromkeys(dropped) if not re.match(r"//|[a-zA-Z][a-zA-Z0-9+.-]+:", link)]
        yield _write_copy(root, work), [f"Left out a linked picture outside the SVG's folder: {link[:200]!r}" for link in local]


def _as_shown(data):
    """A picture as browsers show it, or None if resvg does too.

    resvg takes the four inks of a print (CMYK) JPEG for red, green, blue and opacity, and leaves a turned phone photo on its side.
    """
    try:
        with Image.open(io.BytesIO(data), formats=("JPEG", "PNG", "WEBP")) as picture:
            if picture.mode != "CMYK" and picture.getexif().get(ExifTags.Base.Orientation) not in range(2, 9):
                return None
            icc = picture.info.get("icc_profile", b"")
            picture = ImageOps.exif_transpose(picture)
            if picture.mode == "CMYK":
                try:
                    picture = ImageCms.profileToProfile(picture, io.BytesIO(icc), ImageCms.createProfile("sRGB"), outputMode="RGB")
                except (ImageCms.PyCMSError, OSError):      # no profile, or a damaged one
                    picture = picture.convert("RGB")
            shown = io.BytesIO()
            picture.save(shown, "PNG", compress_level=1)
            return shown.getvalue()
    except (OSError, SyntaxError, ValueError, Image.DecompressionBombError):
        return None         # not such a picture, or a damaged one: resvg leaves it out


@contextlib.contextmanager
def _with_pictures_as_shown(svg_path, base_dir, out_dir):
    """The SVG, with the pictures that resvg would show wrong replaced. The links in it must be contained already."""
    root, changed = _read_svg(svg_path), False
    for elem, key, link in _picture_links(root):
        embedded = re.match(r"data:image/(?!svg)[^,]*;base64,", link, re.I)
        try:
            shown = _as_shown(base64.b64decode(link[embedded.end():]) if embedded else (base_dir / link).read_bytes())
        except (OSError, ValueError):       # a file that is missing gets a warning later
            continue
        if shown:
            elem.set(key, "data:image/png;base64," + base64.b64encode(shown).decode())
            changed = True
    if not changed:
        yield svg_path
        return
    with tempfile.TemporaryDirectory(dir=out_dir) as work:
        yield _write_copy(root, work)


def _find_missing_linked_images(svg_path, base_dir):
    try:
        tree = ET.parse(svg_path)
    except (ET.ParseError, OSError):
        return []
    svg = "{http://www.w3.org/2000/svg}"
    xlink_href = "{http://www.w3.org/1999/xlink}href"
    missing = []
    for elem in tree.iter():
        if elem.tag not in ("image", "feImage", f"{svg}image", f"{svg}feImage"):
            continue
        href = elem.get("href", elem.get(xlink_href, "")).strip()
        try:
            url = urlsplit(href)
            name = Path(unquote(url.path))
            if url.scheme or url.netloc or not url.path or name.anchor:
                continue
            asset = (base_dir / name).resolve()
            if asset.is_relative_to(base_dir) and not asset.is_file():
                missing.append(href)
        except (OSError, RuntimeError, ValueError):
            # An invalid or unreadable relative reference is also unavailable.
            missing.append(href)
    return list(dict.fromkeys(missing))


# CSS variables also work in these attributes, but not in others, such as transform.
STYLE_ATTRIBUTES = {
    "color", "fill", "fill-opacity", "flood-color", "flood-opacity", "font-family", "font-size", "font-weight", "lighting-color", "opacity",
    "stop-color", "stop-opacity", "stroke", "stroke-dasharray", "stroke-opacity", "stroke-width", "style"}
DEFINITION = re.compile(r"(?:^|(?<=;))\s*(--[\w-]+)\s*:([^;{}]*);?")


def _fill_in(css, find, depth=0):
    """Replace each var(--name, fallback) that has a value, and leave the others. find(name) gives a text, None, or False for "not sure"."""
    done, at = [], 0
    while found := re.compile(r"\bvar\(", re.I).search(css, at):
        level, comma = 1, None
        for mark in re.compile("[(),]").finditer(css, found.end()):
            level += {"(": 1, ")": -1}.get(mark[0], 0)
            if mark[0] == "," and level == 1 and comma is None:
                comma = mark.start()
            if not level:
                break
        if level:
            break
        value = find(css[found.end():comma or mark.start()].strip())
        if value is None and comma and depth < 50:
            value = _final(css[comma + 1:mark.start()], find, depth + 1)
        done += [css[at:found.start()], value.strip() if value else css[found.start():mark.end()]]
        at = mark.end()
    return "".join(done) + css[at:]


def _final(css, find, depth=0):
    """A value without any variable left. None if there is none, or if it grows without an end."""
    value = _fill_in(css, find, depth)
    return value if len(value) < 5000 and "var(" not in value.lower() else None


def _definitions(css):
    return {name: value.replace("!important", "").strip() for name, value in DEFINITION.findall(css)}


def _rules(css):
    """The selectors and contents of the rules in a style sheet, but not of those inside a block such as @media."""
    text, at = [], 0
    while (start := css.find("/*", at)) >= 0:
        text.append(css[at:start])
        at = css.find("*/", start) + 2
        if at < 2:
            at = len(css)
    css = "".join(text) + css[at:]
    level = start = 0
    for mark in re.finditer("[{}]", css):
        if mark[0] == "{":
            level += 1
            if level == 1:
                selectors, start = css[start:mark.start()].rpartition(";")[2], mark.end()
        elif level:
            level -= 1
            if not level:
                if not selectors.lstrip().startswith("@"):
                    yield {selector.strip() for selector in selectors.split(",")}, css[start:mark.start()]
                start = mark.end()


class _Variables:
    """Resolve a custom property in the scope where it was declared."""

    def __init__(self, definitions, unsure, parent=None):
        self.definitions = definitions
        self.unsure = unsure
        self.parent = parent
        self.values = {}
        self.active = parent.active if parent is not None else []

    def find(self, name):
        if name in self.unsure or len(self.active) > 50:
            return False
        scope = self
        while scope and name not in scope.definitions:
            scope = scope.parent
        if scope is None:
            return None
        if name not in scope.values:
            key = (scope, name)
            if key in self.active:
                # Every member of the cycle is invalid, even if a declaration
                # inside it provides a fallback. The caller may use its own.
                for owner, prop in self.active[self.active.index(key):]:
                    owner.values[prop] = None
                return None
            self.active.append(key)
            value = _final(scope.definitions[name], scope.find)
            self.active.pop()
            scope.values.setdefault(name, value)
        return scope.values[name]


def _write_variables(inp, out_dir):
    """Write the values of CSS variables into a copy of the SVG: resvg does not know them and leaves the paint black or out.

    A variable that a part of the drawing changes through a class stays as it is, because that needs all rules of CSS.
    """
    with open(inp, "rb") as f:
        if b"var(" not in f.read().lower():
            return inp
    try:
        tree = ET.parse(inp)
    except (ET.ParseError, LookupError, ValueError):
        return inp      # resvg explains what is wrong
    root = tree.getroot()
    sheets = [element for element in root.iter() if element.tag.rpartition("}")[2] == "style" and element.text]
    general, unsure = {}, set()
    for sheet in sheets:
        for selectors, css in _rules(sheet.text):
            if selectors <= {":root", "svg"}:
                general.update(_definitions(css))
            else:
                unsure |= _definitions(css).keys()
    general.update(_definitions(root.get("style", "")))
    if any(element.tag.rpartition("}")[2] == "use" for element in root.iter()):     # its variables reach what it refers to
        for element in root.iter():
            if element is not root:
                unsure |= _definitions(element.get("style", "")).keys()
    variables = _Variables(general, unsure)
    changed = set()     # by the style of a part of the drawing
    waiting = [(root, variables)]
    while waiting:
        element, local = waiting.pop()
        own = _definitions(element.get("style", "")) if element is not root else {}
        if own:
            changed |= own.keys()
            local = _Variables(own, unsure, local)
        for name in STYLE_ATTRIBUTES.intersection(element.keys()):
            css = element.get(name)
            if name == "style":
                # usvg stops parsing inline styles at the first custom property.
                css = DEFINITION.sub("", css)
            if "var(" in css.lower():
                css = _fill_in(css, local.find)
            element.set(name, css)
        waiting += [(child, local) for child in element]
    for sheet in sheets:
        sheet.text = _fill_in(sheet.text, lambda name: False if name in changed else variables.find(name))
    handle, out = tempfile.mkstemp(".svg", dir=out_dir)
    with os.fdopen(handle, "wb") as f:
        tree.write(f, encoding="utf-8")
    return out


def _write_utf8(inp, out_dir):
    """Write a UTF-8 copy of an SVG that is in UTF-16 or in the encoding it declares: resvg reads only UTF-8."""
    with open(inp, "rb") as f:
        data = f.read()
    if data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        encoding = "utf-16"
    elif data.startswith((b"<\0", b"\0<")):
        encoding = "utf-16-le" if data[0] else "utf-16-be"
    else:
        try:
            data.decode("utf-8")
            return inp      # whatever it declares, this is how it was always read
        except UnicodeDecodeError:
            declared = re.match(rb"<\?xml\s[^>]*?\bencoding\s*=\s*[\"']([\w.-]+)[\"']", data)
        try:
            encoding = codecs.lookup(declared[1].decode("ascii")).name if declared else ""
        except LookupError:
            return inp
        # Only character sets. Python also registers transforms such as unicode_escape.
        if not encoding.startswith(("iso8859-", "cp", "mac-", "koi8-", "shift_jis", "euc_", "big5", "gb")):
            return inp
    try:
        text = data.decode(encoding)
    except UnicodeDecodeError:
        return inp          # resvg explains what is wrong
    text = re.sub(r"\A<\?xml\s[^>]*\?>", "", text)     # UTF-8 needs no declaration
    handle, out = tempfile.mkstemp(".svg", dir=out_dir)
    with os.fdopen(handle, "w", encoding="utf-8", newline="") as f:
        f.write(text)
    return out


@contextlib.contextmanager
def _readable(inp, out_dir):
    """The SVG in a form that resvg reads in full: UTF-8, with the values of CSS variables."""
    text = _write_utf8(inp, out_dir)
    path = text
    try:
        path = _write_variables(text, out_dir)
        yield path
    finally:
        for copy in {text, path} - {inp}:
            os.remove(copy)


def render_raster(inp, s, out_dir):
    width = int(s.get("width") or 0)
    height = int(s.get("height") or 0)
    zoom = float(s.get("zoom", 1.0))
    # Without dpi, sizes in mm/in/pt are rejected. Linked images are next to the SVG.
    kwargs = {"dpi": 96, "resources_dir": os.path.dirname(os.path.abspath(inp))}
    if width > 0:
        kwargs["width"] = width
    if height > 0:
        kwargs["height"] = height
    if width == 0 and height == 0 and zoom != 1.0:
        kwargs["zoom"] = zoom

    base_dir = Path(inp).parent.resolve()
    with _readable(inp, out_dir) as readable, _contained(readable, out_dir, base_dir) as (drawing, warnings):
        _check_size(drawing, width, height, zoom, out_dir)
        with _with_pictures_as_shown(drawing, base_dir, out_dir) as shown:
            png_bytes = resvg_py.svg_to_bytes(svg_path=shown, **kwargs)
        missing = _find_missing_linked_images(drawing, base_dir)
    out = os.path.join(out_dir, "rendered.png")
    with open(out, "wb") as f:
        f.write(png_bytes)
    w, h = _png_size(png_bytes)
    props = {"width": w, "height": h, "format": "png"}
    warnings += [f"Missing linked SVG image: {link!r}" for link in missing]
    if warnings:
        props["warnings"] = warnings
    return {"image": {"path": out, "format": "png", "props": props}}


def svg_normalize(inp, s, out_dir):
    indent = int(s.get("indent", 2))
    out = os.path.join(out_dir, "normalized.svg")
    with _readable(inp, out_dir) as readable, _contained(readable, out_dir, Path(inp).parent.resolve()) as (drawing, warnings):
        warnings += _outline_text(drawing, out, [*_resources(inp), "--indent", str(indent) if indent > 0 else "none"])
    with open(out, encoding="utf-8") as f:
        svg = f.read()
    props = {"paths": svg.count("<path"), "bytes": os.path.getsize(out), "format": "svg"}
    if warnings:
        props["warnings"] = warnings
    return {"vector": {"path": out, "format": "svg", "props": props}}


def text_to_path(inp, s, out_dir):
    default_font = str(s.get("default_font", "sans-serif")).strip() or "sans-serif"
    out = os.path.join(out_dir, "outlined.svg")
    with _readable(inp, out_dir) as readable, _contained(readable, out_dir, Path(inp).parent.resolve()) as (drawing, warnings):
        warnings += _outline_text(drawing, out, _resources(inp), default_font)
    with open(out, encoding="utf-8") as f:
        svg = f.read()
    props = {"paths": svg.count("<path"), "remaining_text_nodes": svg.count("<text"),
             "bytes": os.path.getsize(out), "format": "svg"}
    if warnings:
        props["warnings"] = warnings
    return {"vector": {"path": out, "format": "svg", "props": props}}


def _convert(inp, s, out_dir, kind, writer_class):
    plain, out = os.path.join(out_dir, "plain.svg"), os.path.join(out_dir, f"artwork.{kind}")
    with _readable(inp, out_dir) as drawing:
        warnings = _outline_text(drawing, plain, [*_resources(inp), "--indent", "none"])
        warnings += [f"Missing linked SVG image: {link!r}"
                     for link in _find_missing_linked_images(drawing, Path(inp).parent.resolve())]
    art = artwork.Artwork(ET.parse(plain).getroot(), int(s.get("picture_dpi", 300)))
    os.remove(plain)
    millimetres = 25.4 / 96
    scale = float(s.get("width", 0)) / (art.size[0] * millimetres) or 1.0
    width, height = (size * scale for size in art.size)
    writer = writer_class(width, height)
    art.paint(writer, scale)
    with open(out, "wb") as f:
        f.write(writer.finish())
    if art.pictures:
        which = "1 part is" if art.pictures == 1 else f"{art.pictures} parts are"
        warnings.append(f"{which} a picture of about {art.lowest_dpi:.0f} dots per inch, because {kind.upper()} has no way "
                        "to draw them as shapes, such as see-through colours, blur or photos")
    props = {"width_mm": round(width * millimetres, 2), "height_mm": round(height * millimetres, 2),
             "pictures": art.pictures, "bytes": os.path.getsize(out), "format": kind}
    if warnings:
        props["warnings"] = warnings
    return {"artwork": {"path": out, "format": kind, "props": props}}


def to_eps(inp, s, out_dir):
    return _convert(inp, s, out_dir, "eps", eps.Writer)


def to_emf(inp, s, out_dir):
    return _convert(inp, s, out_dir, "emf", emf.Writer)


HANDLERS = {
    "vector.convert.emf": to_emf,
    "vector.convert.eps": to_eps,
    "vector.render.raster": render_raster,
    "vector.svg.normalize": svg_normalize,
    "vector.text.to-path": text_to_path,
}


def invoke(params):
    cap = params["capability"].split("@")[0]
    if cap not in HANDLERS:
        raise LookupError(cap)
    return {"outputs": HANDLERS[cap](params["inputs"]["vector"]["path"],
                                     params.get("settings") or {}, params["output_dir"])}


def describe(_params):
    return {"provider": PROVIDER, "upstream_version": getattr(resvg_py, "__version__", "0.51.0"),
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
                resp = _error(rid, "protocol.unknown-method", f"unknown method {req.get('method')!r}", "use describe or invoke")
            else:
                resp = {"jsonrpc": "2.0", "id": rid, "result": method(req.get("params") or {})}
        except LookupError as exc:
            resp = _error(rid, "provider.unsupported", f"resvg does not implement {exc}", "check machine.yaml bindings")
        except Exception as exc:
            resp = _error(rid, "provider.failed", f"{type(exc).__name__}: {exc}", "check that the input is a valid SVG")
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
