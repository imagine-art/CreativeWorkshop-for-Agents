"""A QR code in the colours of a brand, with softer shapes and a logo, that is read back before it is handed over.

A scanner repairs what a logo hides, as long as every block of the code keeps enough whole codewords. So the space for
the logo may use up half of that at most, counted block by block. Dirt and glare have the other half. Where a logo would
take more, the code gets more squares.
"""
import base64
import gzip
import io
import math
import os
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
import zlib
from collections import namedtuple
from functools import lru_cache

import resvg_py
import segno
import zxingcpp
from PIL import Image, ImageChops, ImageCms, ImageDraw, ImageFilter, ImageOps, UnidentifiedImageError
from segno import consts, writers

SVG, XLINK = "http://www.w3.org/2000/svg", "http://www.w3.org/1999/xlink"
GAP = 0.6                   # squares between the logo and the nearest dot
MOST_SPENT = 0.5            # of what a scanner can repair
MOST_VERSIONS_UP = 6        # smaller squares are harder to scan, so a code may not grow without end
LEAST_CONTRAST = 2.5        # a common scanner missed one steady photo in five at 2, and at most one in twenty at 2.5
LEAST_SHARE = 0.55          # of the darkness of the dots for the corner marks, and the other way round. Next to black dots,
                            # a common scanner missed most hard photos of marks at 0.45, and none at 0.55
LOGO_PIXELS = 1024          # enough for a logo 9 cm wide in print
MOST_BYTES = 64 * 1024 * 1024       # of an SVG logo, once unpacked
EMBEDDED = tuple(f"data:image/{kind}" for kind in ("png", "jpeg", "jpg", "gif", "webp"))        # pictures that usvg can read
DOT = 0.46                  # radius of a round dot in squares
# How far the corners of a mark are rounded: its ring outside, its ring inside and its middle, each as a share of its own
# side. The scanners in most apps read the middle row like a square one, but OpenCV's basic one misses many. Full circles
# stop some others too.
SOFT = {"square": (0, 0, 0), "rounded": (0.18, 0.1, 0.2), "round": (0.5, 0.5, 0.5)}
Palette = namedtuple("Palette", "dark end marks paper contrast")


def _colour(value, name):
    try:
        red, green, blue, alpha = writers._color_to_rgba(str(value).strip(), alpha_float=False)
    except (ValueError, KeyError, IndexError):
        raise ValueError(f"{name} {value!r} is not a colour. Write it like #1a2b3c") from None
    if alpha != 255:
        raise ValueError(f"{name} {value!r} is see-through. Choose a solid colour")
    return red, green, blue


def _light(colour):
    """How much light a colour sends back, from 0 for black to 1 for white."""
    parts = [c / 255 / 12.92 if c <= 10 else ((c / 255 + 0.055) / 1.055) ** 2.4 for c in colour]
    return 0.2126 * parts[0] + 0.7152 * parts[1] + 0.0722 * parts[2]


def _contrast(colour, paper):
    return (_light(paper) + 0.05) / (_light(colour) + 0.05)


def _hex(colour):
    return "#%02x%02x%02x" % tuple(colour)


def _depth(ink, paper):
    """How much darker an ink is than the background for a scanner, which sees greys only. Of the two common ways to turn
    a colour into grey, the one that makes the ink paler counts."""
    return min(sum((back - part) * share for back, part, share in zip(paper, ink, shares))
               for shares in ((0.299, 0.587, 0.114), (0.2126, 0.7152, 0.0722)))


def _scans(ink, paper, least):
    """Whether an ink stands out from the background, and is dark enough not to be lost next to a darker one."""
    return _contrast(ink, paper) >= LEAST_CONTRAST and _depth(ink, paper) >= least


def _palette(s):
    """The colours of the dots, the end of their fade, the corner marks and the background, and the weakest contrast."""
    clear = str(s.get("light", "#ffffff")).strip().lower() in ("transparent", "none")
    paper = (255, 255, 255) if clear else _colour(s.get("light", "#ffffff"), "light")
    inks = {name: _colour(s[name], name) if str(s.get(name) or "").strip() else None for name in ("dark_end", "corner_color")}
    inks = {"dark": _colour(s.get("dark", "#000000"), "dark"), **inks}
    for name, ink in inks.items():
        if ink is None:
            continue
        beside, parts = {"dark": ("corner_color", "corner marks"), "corner_color": ("dark", "dots")}.get(name, ("", ""))
        least = LEAST_SHARE * _depth(inks[beside], paper) if inks.get(beside) else 0
        if _scans(ink, paper, least):
            continue
        if _light(ink) >= _light(paper):
            raise ValueError(f"{name} {_hex(ink)} is not darker than the background, and many scanners cannot read light dots on a "
                             "dark background. Make the dots the darker colour. On a dark page, keep the light square around them")
        shades = ([round(part * step / 100) for part in ink] for step in range(99, -1, -1))
        shade = next((_hex(shade) for shade in shades if _scans(shade, paper, least)), None)
        if _contrast(ink, paper) < LEAST_CONTRAST:
            raise ValueError(f"{name} {_hex(ink)} is too close to the background to scan well (contrast {_contrast(ink, paper):.1f}, "
                             f"and it takes {LEAST_CONTRAST:g}). " + (f"Use {shade} or darker, or a" if shade else "Choose a") + " lighter background")
        raise ValueError(f"{name} {_hex(ink)} is much paler than the {parts}, and scanners can lose it next to them. "
                         f"Use {shade} or darker, or paler {parts}")
    return Palette(inks["dark"], inks["dark_end"], inks["corner_color"], None if clear else paper,
                   min(_contrast(ink, paper) for ink in inks.values() if ink))


def _alignment(version):
    """The middles of the small marks that keep a large code straight."""
    at = consts.ALIGNMENT_POS[version - 2] if version > 1 else ()
    return [(r, c) for r in at for c in at if (r, c) not in ((at[0], at[0]), (at[0], at[-1]), (at[-1], at[0]))]


@lru_cache(maxsize=None)
def _codewords(version):
    """The codeword that each square of data belongs to. They run up and down in columns of two, from the right."""
    size = 17 + 4 * version
    fixed = {(r, c) for r in range(size) for c in range(size)
             if r == 6 or c == 6 or (r < 9 and (c < 9 or c >= size - 8)) or (c < 9 and r >= size - 8)
             or (version > 6 and ((r < 6 and c >= size - 11) or (c < 6 and r >= size - 11)))}
    for r, c in _alignment(version):
        fixed.update((r + down, c + across) for down in range(-2, 3) for across in range(-2, 3))
    squares = []
    for turn, right in enumerate([*range(size - 1, 6, -2), 5, 3, 1]):
        for r in range(size) if turn % 2 else range(size - 1, -1, -1):
            squares += [(r, c) for c in (right, right - 1) if (r, c) not in fixed]
    return {square: n // 8 for n, square in enumerate(squares)}


def _blocks(version, error):
    """The block of every codeword, in the order they are drawn, and how many wrong ones each block can repair."""
    blocks = [part.num_data for part in consts.ECC[version][consts.ERROR_MAPPING[error]] for _ in range(part.num_blocks)]
    part = consts.ECC[version][consts.ERROR_MAPPING[error]][0]
    spare = part.num_total - part.num_data
    order = [n for turn in range(max(blocks)) for n, data in enumerate(blocks) if turn < data]
    return order + [n for _ in range(spare) for n in range(len(blocks))], spare // 2


def _spent(version, error, hidden):
    """The share of a scanner's repairs that the hidden squares use up, in the block that is hit hardest."""
    if any(not 8 < place < 9 + 4 * version for square in hidden for place in square):
        return math.inf             # it would cover a corner mark or a timing line
    order, repairs = _blocks(version, error)
    words = _codewords(version)
    lost = [0] * (max(order) + 1)
    for word in {words[square] for square in hidden if square in words}:
        if word < len(order):       # the last few squares can be padding
            lost[order[word]] += 1
    return max(lost) / repairs


def _hidden(size, wide, high, oval):
    """The squares to leave out for a logo of this many squares in the middle."""
    across, down, found = wide / 2 + GAP - 1e-6, high / 2 + GAP - 1e-6, set()
    reach = range(int(size / 2 - max(across, down)), math.ceil(size / 2 + max(across, down)))
    for r in reach:
        for c in reach:
            x, y = max(abs(c + 0.5 - size / 2) - 0.5, 0), max(abs(r + 0.5 - size / 2) - 0.5, 0)
            if (x / across) ** 2 + (y / down) ** 2 < 1 if oval else x < across and y < down:
                found.add((r, c))
    return found


@lru_cache(maxsize=16)
def _encode(text, error, version=None):
    try:
        return segno.make_qr(text, error=error, version=version)
    except segno.DataOverflowError:
        raise ValueError(f"the text is too long for a QR code at error correction {error} ({len(text)} characters). "
                         "Shorten it, choose a lower one, or put the text online and encode its link") from None


def _fit(text, error, logo, percent):
    """The smallest code that can spare the room for the logo, the squares it leaves out, the size of the logo and its cost."""
    least = _encode(text, error).version
    for version in range(least, min(least + MOST_VERSIONS_UP, 40) + 1):
        code, size = _encode(text, error, version), 17 + 4 * version
        room = max(3, 2 * round((size * percent / 100 + 2 * GAP - 1) / 2) + 1)      # odd like the code, so the gap is even
        longer = room - 2 * GAP
        wide, high = longer * min(1, logo["ratio"]), longer * min(1, 1 / logo["ratio"])
        hidden = _hidden(size, wide, high, logo["oval"])
        spent = _spent(version, code.error, hidden)
        if spent <= MOST_SPENT:
            return code, hidden, wide, high, spent
    return None


def _place(text, error, logo, percent):
    if logo is None:
        return _encode(text, error), set(), 0, 0, 0
    found = _fit(text, error, logo, percent)
    if found:
        return found
    smaller = next((size for size in range(math.ceil(percent) - 1, 4, -1) if _fit(text, error, logo, size)), None)
    raise ValueError(f"a logo of {percent:g}% would hide more than a scanner can safely repair. "
                     + (f"Make logo_size {smaller} or smaller" if smaller else "Shorten the text")
                     + ("" if error == "H" else ", or choose error correction H"))


def _number(value):
    return f"{value:.3f}".rstrip("0").rstrip(".") or "0"


def _point(x, y):
    return f"{_number(x)} {_number(y)}"


def _outline(squares, soft):
    """One path around all squares that touch. Drawn one by one, hairlines would show between them."""
    edges = {}          # every step along the border, with the squares on its right
    for r, c in sorted(squares):
        for beside, step in (((r - 1, c), (c, r, 1, 0)), ((r, c + 1), (c + 1, r, 0, 1)),
                             ((r + 1, c), (c + 1, r + 1, -1, 0)), ((r, c - 1), (c, r + 1, 0, -1))):
            if beside not in squares:
                edges[step] = True
    path = ""
    while edges:
        first = step = next(iter(edges))
        corners = []
        while not corners or step != first:
            x, y, across, down = step
            del edges[step]
            x, y = x + across, y + down
            # Where two squares only touch with a corner, trying the right turn first stays with the same square
            step = next(option for option in ((x, y, -down, across), (x, y, across, down), (x, y, down, -across))
                        if option in edges or option == first)
            if step[2:] != (across, down):
                corners.append((x, y, across, down, *step[2:]))
        for n, (x, y, across, down, on, off) in enumerate(corners):
            radius = soft if (on, off) == (-down, across) else 0        # only corners that stick out are softened
            path += ("L" if n else "M") + _point(x - across * radius, y - down * radius)
            if radius:
                path += f"A{_number(radius)} {_number(radius)} 0 0 1 " + _point(x + on * radius, y + off * radius)
        path += "Z"
    return path


def _box(x, y, side, radius, sweep=1):
    """A square with round corners. With sweep 0 it runs the other way round, which cuts a hole."""
    ends = [((x + side - radius, y), (x + side, y + radius)), ((x + side, y + side - radius), (x + side - radius, y + side)),
            ((x + radius, y + side), (x, y + side - radius)), ((x, y + radius), (x + radius, y))]
    if not sweep:
        ends = [(b, a) for a, b in reversed(ends)]
    path = ""
    for n, (before, after) in enumerate(ends):
        path += ("L" if n else "M") + _point(*before)
        if radius:
            path += f"A{_number(radius)} {_number(radius)} 0 0 {sweep} {_point(*after)}"
    return path + "Z"


def _mark(x, y, side, look):
    """A corner mark of 7 squares or an alignment mark of 5: a ring one square thick around a solid middle."""
    ring, hole, middle = SOFT[look]
    return (_box(x, y, side, ring * side) + _box(x + 1, y + 1, side - 2, hole * (side - 2), sweep=0)
            + _box(x + 2, y + 2, side - 4, middle * (side - 4)))


def _srgb(image):
    """The colours of a picture as a browser shows them, in 8 bits, with its transparency."""
    if image.mode.startswith("I;16") or image.mode == "I":
        image = image.convert("I").point(lambda value: value / 257).convert("L")
    alpha = image.convert("RGBA").getchannel("A") if image.has_transparency_data else None
    icc = image.info.get("icc_profile")
    kind = "CMYK" if image.mode == "CMYK" else "L" if image.mode in ("1", "L", "LA") else "RGB"
    result = None
    if icc and icc[16:20] == {"CMYK": b"CMYK", "L": b"GRAY", "RGB": b"RGB "}[kind]:
        try:
            result = ImageCms.profileToProfile(image.convert(kind), ImageCms.ImageCmsProfile(io.BytesIO(icc)),
                                               ImageCms.createProfile("sRGB"), outputMode="RGB")
        except (ImageCms.PyCMSError, OSError):
            pass                    # a damaged profile is no reason to refuse the logo
    result = result or image.convert("RGB")
    if alpha:
        result.putalpha(alpha)
    return result.convert("RGBA")


def _read_svg(path):
    """The drawing in an SVG logo, also a compressed one, if it holds all that it needs."""
    try:
        with open(path, "rb") as f:
            packed = f.read(2) == b"\x1f\x8b"
        with (gzip.open if packed else open)(path, "rb") as f:
            root = ET.fromstring(f.read(MOST_BYTES))
    except (ET.ParseError, EOFError, LookupError, OSError, ValueError, zlib.error) as error:
        raise ValueError(f"the logo must be a picture or an SVG, and this one cannot be read: {error}") from None
    for part in root.iter():
        if not isinstance(part.tag, str) or part.tag.rpartition("}")[2] not in ("image", "feImage"):
            continue
        links = [value.strip().lower() for name, value in part.attrib.items() if name.rpartition("}")[2] == "href"]
        # usvg follows any path, so a logo from a stranger could put a private picture into a code that is then shared.
        # Without a word, it leaves out a picture in a format that it does not know.
        if not all(link.startswith((*EMBEDDED, "#")) for link in links if link):
            raise ValueError("the logo needs a picture from another file, or one in a format that cannot be used. "
                             "Embed it as PNG or JPEG in the design app, or use a PNG for the whole logo")
    return ET.tostring(root)


def _usvg(path, out):
    """The same drawing with plain shapes only: styles, symbols, scripts and lettering are resolved."""
    name = "usvg.exe" if os.name == "nt" else "usvg"
    folder = os.environ.get("CW_BIN_DIR") or os.path.join(os.path.dirname(os.path.dirname(sys.executable)), "bin")
    drawing = _read_svg(path)
    own = f"logo-{zlib.crc32(drawing):08x}-"        # so that two codes on one page keep to their own parts
    # usvg takes the serif font for one that is missing, without a word. An impossible name makes it tell.
    run = subprocess.run([os.path.join(folder, name), "--indent", "none", "--id-prefix", own, "--font-family", "?",
                          "--serif-family", "?", "-", out], input=drawing, capture_output=True)
    said = (run.stderr or run.stdout).decode("utf-8", "replace").strip()
    if run.returncode:
        raise ValueError(f"the logo must be a picture or an SVG, and this one cannot be read: {said[-200:]}")
    if "No match for" in said:
        raise ValueError("the logo has lettering whose font is not on this computer. "
                         "Convert the text to outlines in the design app, or use a PNG")
    return ET.parse(out).getroot()


def _look(logo, paper):
    """Cut off the empty edges, and see whether the logo leaves its corners free, so that dots can follow its curve."""
    look = logo["look"]
    ground = Image.new("RGBA", look.size, paper)
    apart = ImageChops.difference(Image.alpha_composite(ground, look).convert("RGB"), ground.convert("RGB"))
    seen = ImageChops.lighter(ImageChops.lighter(*apart.split()[:2]), apart.getchannel("B")).point(lambda v: 255 * (v > 16))
    box = seen.getbbox()
    if box is None:
        raise ValueError("the logo cannot be seen on this background. Use a logo in another colour, or change light")
    wide, high = box[2] - box[0], box[3] - box[1]
    outside = Image.new("L", (256, 256), 255)
    ImageDraw.Draw(outside).ellipse((-3, -3, 258, 258), fill=0)
    alpha = look.getchannel("A").crop(box).resize((256, 256), Image.Resampling.BILINEAR)
    logo.update(box=box, ratio=wide / high, oval=ImageChops.multiply(alpha, outside).getextrema()[1] < 40)
    return logo


def read_logo(path, paper, folder):
    """The logo as shapes or as a picture, with the part of it that can be seen."""
    try:
        with Image.open(path) as image:
            image.load()
            picture = _srgb(ImageOps.exif_transpose(image))
    except UnidentifiedImageError:
        plain = os.path.join(folder, "logo.svg")
        try:
            root = _usvg(path, plain)
            size = [float(re.match(r"[\d.eE+-]+", root.get(side))[0]) for side in ("width", "height")]
            drawn = resvg_py.svg_to_bytes(svg_path=plain, skip_system_fonts=True,
                                          **{"width" if size[0] >= size[1] else "height": LOGO_PIXELS})
        finally:
            if os.path.exists(plain):
                os.remove(plain)
        look = Image.open(io.BytesIO(bytes(drawn))).convert("RGBA")
        return _look({"look": look, "shapes": list(root), "zoom": (size[0] / look.width, size[1] / look.height)}, paper)
    except (OSError, SyntaxError, Image.DecompressionBombError) as error:
        raise ValueError(f"the logo cannot be read: {error}") from None
    picture.thumbnail((4 * LOGO_PIXELS, 4 * LOGO_PIXELS))
    return _look({"look": picture}, paper)


def _add_logo(svg, logo, middle, wide, high):
    left, top, right, bottom = logo["box"]
    place = {"x": _number(middle - wide / 2), "y": _number(middle - high / 2), "width": _number(wide), "height": _number(high)}
    if "shapes" in logo:
        x, y = logo["zoom"]
        inside = ET.SubElement(svg, f"{{{SVG}}}svg", {**place, "viewBox": " ".join(
            _number(n) for n in (left * x, top * y, (right - left) * x, (bottom - top) * y))})
        inside.extend(logo["shapes"])
        return
    picture = logo["look"].crop(logo["box"])
    picture.thumbnail((LOGO_PIXELS, LOGO_PIXELS), Image.Resampling.LANCZOS)
    files = {"png": io.BytesIO()}
    picture.save(files["png"], "PNG", optimize=True)
    if picture.getchannel("A").getextrema()[0] == 255:      # a photo takes far less room as a JPEG
        picture.convert("RGB").save(files.setdefault("jpeg", io.BytesIO()), "JPEG", quality=92, subsampling=0)
    kind, data = min(files.items(), key=lambda item: item[1].tell())
    ET.SubElement(svg, f"{{{SVG}}}image", {**place, "preserveAspectRatio": "none",
                                          f"{{{XLINK}}}href": f"data:image/{kind};base64," + base64.b64encode(data.getvalue()).decode()})


def _draw(code, hidden, s, palette, border):
    """The code in units of one square, without its logo."""
    size, dots, look = len(code.matrix), str(s.get("dots", "rounded")), str(s.get("corners", "square"))
    squares = {(r + border, c + border) for r, row in enumerate(code.matrix) for c, value in enumerate(row)
               if value and (r, c) not in hidden and not (r < 7 and (c < 7 or c >= size - 7) or c < 7 and r >= size - 7)}
    small = ""
    for r, c in _alignment(code.version):
        mark = {(r + down, c + across) for down in range(-2, 3) for across in range(-2, 3)}
        if not mark & hidden:
            squares -= {(y + border, x + border) for y, x in mark}
            small += _mark(c - 2 + border, r - 2 + border, 5, look)
    if dots == "round":
        body = "".join(f"M{_point(c + 0.5 - DOT, r + 0.5)}a{DOT} {DOT} 0 1 1 {_number(2 * DOT)} 0a{DOT} {DOT} 0 1 1 {_number(-2 * DOT)} 0Z"
                       for r, c in sorted(squares))
    else:
        body = _outline(squares, 0.5 if dots == "rounded" else 0)
    large = "".join(_mark(c + border, r + border, 7, look) for r, c in ((0, 0), (0, size - 7), (size - 7, 0)))
    full = str(size + 2 * border)
    pixels = str(int(s.get("scale", 16)) * (size + 2 * border))
    svg = ET.Element(f"{{{SVG}}}svg", {"width": pixels, "height": pixels, "viewBox": f"0 0 {full} {full}"})
    ink = _hex(palette.dark)
    if palette.end:
        name = f"fade-{ink[1:]}-{_hex(palette.end)[1:]}-{border}-{size}"
        fade = ET.SubElement(ET.SubElement(svg, f"{{{SVG}}}defs"), f"{{{SVG}}}linearGradient", {
            "id": name, "gradientUnits": "userSpaceOnUse", "x1": str(border), "y1": str(border),
            "x2": str(size + border), "y2": str(size + border)})
        ET.SubElement(fade, f"{{{SVG}}}stop", {"offset": "0", "stop-color": ink})
        ET.SubElement(fade, f"{{{SVG}}}stop", {"offset": "1", "stop-color": _hex(palette.end)})
        ink = f"url(#{name})"
    if palette.paper:
        ET.SubElement(svg, f"{{{SVG}}}rect", {"width": full, "height": full, "fill": _hex(palette.paper)})
    ET.SubElement(svg, f"{{{SVG}}}path", {"fill": ink, "d": body + small + ("" if palette.marks else large)})
    if palette.marks:
        ET.SubElement(svg, f"{{{SVG}}}path", {"fill": _hex(palette.marks), "d": large})
    return svg


def reads(svg, squares, text, paper=(255, 255, 255)):
    """Whether a scanner finds exactly this text when the code is sharp, when it is small and when it is out of focus."""
    for pixels, blur in ((8, 0), (3, 0), (8, 3)):
        drawn = resvg_py.svg_to_bytes(svg_string=svg, width=squares * pixels, background="#ffffff", skip_system_fonts=True)
        picture = ImageOps.expand(Image.open(io.BytesIO(bytes(drawn))).convert("RGB"), 4 * pixels, paper)
        if blur:
            picture = picture.filter(ImageFilter.GaussianBlur(blur))
        found = zxingcpp.read_barcodes(picture, formats=zxingcpp.BarcodeFormat.QRCode)
        if not any(code.text == text for code in found):
            return False
    return True


def write(text, logo, s, out_dir):
    palette = _palette(s)
    paper = palette.paper or (255, 255, 255)
    mark = read_logo(logo, paper, out_dir) if logo else None
    code, hidden, wide, high, spent = _place(text, str(s.get("error_correction", "H")).upper(), mark, float(s.get("logo_size", 22)))
    border = int(s.get("border", 4))
    svg = _draw(code, hidden, s, palette, border)
    squares = len(code.matrix) + 2 * border
    if mark:
        _add_logo(svg, mark, squares / 2, wide, high)
    ET.register_namespace("", SVG)
    ET.register_namespace("xlink", XLINK)
    drawing = ET.tostring(svg, encoding="unicode")
    if not reads(drawing, squares, text, paper):
        raise ValueError("the finished code could not be read back, so it is not handed over. "
                         "Choose a darker colour, a smaller logo_size or square dots")
    out = os.path.join(out_dir, "qr.svg")
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        f.write(drawing)
    side = int(s.get("scale", 16)) * squares
    return {"vector": {"path": out, "format": "svg", "props": {
        "format": "svg", "version": str(code.version), "error": code.error, "width": side, "height": side,
        "contrast": round(palette.contrast, 1), "repairs_left_percent": round(100 * (1 - spent)), "bytes": os.path.getsize(out)}}}
