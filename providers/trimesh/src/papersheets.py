"""Draw a paper pattern as a PDF: a first page that explains it, then the pages to cut."""
import io
import zlib

import numpy as np
from PIL import Image

POINT = 72 / 25.4
PAPER = {"a4": (210, 297), "a3": (297, 420), "letter": (215.9, 279.4), "legal": (215.9, 355.6),
         "tabloid": (279.4, 431.8)}
MOUNTAIN, VALLEY = "[2 1] 0 d", "[3 1 0.4 1] 0 d"
BLEED = 1.2         # millimetres of colour outside a cut, so that a cut slightly off the line leaves no white edge


def _xy(z):
    return f"{z.real:.3f} {z.imag:.3f}"


def _path(points, close=True):
    return f"{_xy(points[0])} m " + " ".join(f"{_xy(p)} l" for p in points[1:]) + (" h" if close else "")


def _rgb(color):
    return " ".join(f"{float(v):.3f}" for v in color)


def _ink(color):
    """Black on light colours, white on dark ones."""
    return "1 1 1" if float(np.dot(color, (0.299, 0.587, 0.114))) < 0.45 else "0 0 0"


def _text(z, size, text, along=1 + 0j, center=False, bold=False):
    if center:
        z = z - along * 0.278 * size * len(text) - 1j * along * 0.36 * size
    turn = f"{along.real:.5f} {along.imag:.5f} {-along.imag:.5f} {along.real:.5f} {_xy(z)}"
    escaped = text.replace("\\", r"\\").replace("(", r"\(").replace(")", r"\)")
    return f"BT /{'B' if bold else 'F'} {size:.2f} Tf {turn} Tm ({escaped}) Tj ET"


def _number(text):
    """A dot marks the foot of a number that would read as another one upside down, such as 6 or 98."""
    return text + "." if set(text) <= set("0689") and text != text[::-1].translate(str.maketrans("69", "96")) else text


def _grown(triangle, by):
    """The triangle with every side moved outwards."""
    along = np.roll(triangle, -1) - triangle
    along /= np.maximum(np.abs(along), 1e-9)
    before = np.roll(along, 1)
    turn = (np.conj(before) * along).imag
    if (turn < 0.05).any():         # a sliver would grow a long spike at its tip
        return triangle
    return triangle + by * (before - along) / turn


def _texture(uv, flat):
    """Place the picture so that the three texture positions land on the three corners of the flat triangle."""
    a = np.array([[p.real, p.imag, 1] for p in uv])
    if abs(np.linalg.det(a)) < 1e-12:
        return None         # this triangle shows a single spot or line of the picture: its plain colour is right
    x, y = np.linalg.solve(a, flat.real), np.linalg.solve(a, flat.imag)
    first = np.floor([uv.real.min() + 1e-6, uv.imag.min() + 1e-6]).astype(int)
    last = np.ceil([uv.real.max() - 1e-6, uv.imag.max() - 1e-6]).astype(int)
    if ((last - first) > 12).any():
        return None
    # Neighbours share a hair of picture, or viewers show a thin gap between them.
    out = [f"q {_path(_grown(flat, 0.04))} W n"]
    for column in range(first[0], last[0]):         # a picture repeats outside its own square
        for row in range(first[1], last[1]):
            place = (x[0], y[0], x[1], y[1], x[2] + column * x[0] + row * x[1], y[2] + column * y[0] + row * y[1])
            out.append("q " + " ".join(f"{v:.5f}" for v in place) + " cm /P Do Q")
    return "\n".join(out + ["Q"])


def _piece(pattern, index, colored, textured):
    """The drawing of one piece, in its own coordinates."""
    model, flat = pattern.model, pattern.flat
    faces = pattern.members[index]
    out = []
    if colored:
        wide = [f"{_rgb(model.colors[f])} RG {_path(flat[f])} S" for f in faces]
        fill = [f"{_rgb(model.colors[f])} rg {_path(flat[f])} f" for f in faces]
        thin = [f"{_rgb(model.colors[f])} RG {_path(flat[f])} S" for f in faces]
        # The thin lines close the hairline gaps that viewers show between triangles.
        out += [f"1 j {2 * BLEED} w", *wide, *fill, "0.1 w", *thin]
        if textured:
            out += [drawn for f in faces if (drawn := _texture(model.skin[f], flat[f]))]
    out.append("0.2 w 1 J 1 j 0.45 G")
    folds = [(f, i, kind) for f, i, kind in pattern.folds if pattern.piece[f] == index]
    tabs = [(f, i, quad) for f, i, quad in pattern.tabs if pattern.piece[f] == index]
    # Tabs are white: glue holds better on bare paper.
    out += [f"1 g {_path(quad)} f" for _, _, quad in tabs] if colored else []
    folds += [(f, i, "mountain") for f, i, _ in tabs]
    for f, i, kind in folds:
        start, end = pattern.edge(f, i)
        shade = "1 G" if colored and _ink(model.colors[f]) == "1 1 1" else "0.35 G"
        out.append(f"{shade} {MOUNTAIN if kind == 'mountain' else VALLEY} {_path([start, end], False)} S")
    out.append("[] 0 d 0 G 0.25 w")
    out += [f"{_path(quad, False)} S" for _, _, quad in tabs]
    has_tab = {(f, i) for f, i, _ in tabs}
    sides = [(f, i) for f, i, g, j in pattern.cuts] + [(g, j) for f, i, g, j in pattern.cuts] + pattern.loose
    out += [f"{_path(pattern.edge(f, i), False)} S" for f, i in sides
            if pattern.piece[f] == index and (f, i) not in has_tab]
    for f, spot, along, size, text, on_face in pattern.labels:
        if pattern.piece[f] == index:
            out.append(f"{_ink(model.colors[f]) if on_face and colored else '0.2 0.2 0.2'} rg "
                       + _text(spot, size, _number(text), along, center=True))
    return "\n".join(out)


def _picture(model, up, colored, texture, width, height):
    """The finished model seen from the front, slightly from above, as pixels on white."""
    x, y, z = model.points.T
    # To the right, away from the viewer, up. GLB and OBJ models face z, the ones that stand on z face -y.
    points = np.stack({"x": (y, z, x), "y": (x, -z, y), "z": (x, y, z)}[up], axis=1)
    turn, tilt = np.radians(-30), np.radians(20)
    side = points[:, 0] * np.cos(turn) - points[:, 1] * np.sin(turn)
    deep = points[:, 0] * np.sin(turn) + points[:, 1] * np.cos(turn)
    view = np.stack([side, points[:, 2] * np.cos(tilt) + deep * np.sin(tilt),
                     points[:, 2] * np.sin(tilt) - deep * np.cos(tilt)], axis=1)     # right, up, to the viewer
    corners = view[model.faces]
    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    light = 0.55 + 0.45 * np.abs(normals @ np.array([-0.35, 0.6, 0.72]))
    low, size = view[:, :2].min(axis=0), np.ptp(view[:, :2], axis=0)
    scale = min((width - 2) / size[0], (height - 2) / size[1])
    flat = ((corners[:, :, 0] - low[0] - size[0] / 2) * scale + width / 2
            + 1j * (height / 2 - (corners[:, :, 1] - low[1] - size[1] / 2) * scale))
    pixels, nearest = np.ones((height, width, 3)), np.full((height, width), -np.inf)
    look = None if texture is None or not colored else np.asarray(texture) / 255
    for f, spot in enumerate(flat):
        whole = ((spot[1] - spot[0]) * np.conj(spot[2] - spot[0])).imag
        if abs(whole) < 1e-9:       # seen from its edge
            continue
        left, right = int(spot.real.min()), int(spot.real.max()) + 2
        top, bottom = int(spot.imag.min()), int(spot.imag.max()) + 2
        grid = np.arange(left, right)[None] + 1j * np.arange(top, bottom)[:, None]
        second = ((grid - spot[0]) * np.conj(spot[2] - spot[0])).imag / whole
        third = ((spot[1] - spot[0]) * np.conj(grid - spot[0])).imag / whole
        weights = np.stack([1 - second - third, second, third], axis=-1)
        depth = weights @ corners[f, :, 2]
        part = nearest[top:bottom, left:right]
        seen = ((weights > -1e-6).all(axis=-1))[:part.shape[0], :part.shape[1]]
        seen &= depth[:part.shape[0], :part.shape[1]] > part
        part[seen] = depth[:part.shape[0], :part.shape[1]][seen]
        color = model.colors[f] if colored else np.full(3, 0.93)
        if look is not None:
            at = weights[:part.shape[0], :part.shape[1]][seen] @ model.skin[f]
            color = look[((1 - at.imag % 1) * look.shape[0]).astype(int) % look.shape[0],
                         (at.real % 1 * look.shape[1]).astype(int) % look.shape[1]]
        pixels[top:bottom, left:right][seen] = color * light[f]
    return Image.fromarray(np.rint(np.clip(pixels, 0, 1) * 255).astype(np.uint8), "RGB").reduce(2)


def _guide(pattern, pages, paper, margin):
    width, height = paper
    size = " x ".join(f"{v:.0f}" for v in np.ptp(pattern.model.points, axis=0))
    y = height - margin - 8
    count = len(pattern.members)
    out = ["0 g", _text(margin + 1j * y, 8, "Paper model", bold=True)]
    out.append(_text(margin + 1j * (y - 8), 4, f"{count} piece{'s' * (count != 1)} on {pages} page{'s' * (pages != 1)}. "
                                               f"Finished size {size} mm."))
    out.append(f"q {width - 2 * margin:.3f} 0 0 {y - 124:.3f} {margin:.3f} 108 cm /M Do Q")
    rows = [("[] 0 d 0 G 0.25 w", "Cut"),
            (f"{MOUNTAIN} 0.35 G 0.2 w", "Fold away from you, so that the printed side is outside"),
            (f"{VALLEY} 0.35 G 0.2 w", "Fold towards you")]
    y = 98
    for style, text in rows:
        out += [f"{style} {_path([margin + 1j * y, margin + 20 + 1j * y], False)} S", "0 g",
                _text(margin + 25 + 1j * (y - 1.3), 4, text)]
        y -= 7
    lines = ["Print at 100 % (actual size), on paper of 120 to 200 g/m2."]
    if pattern.tab:
        lines.append("Fold every tab back and glue it behind the edge with the same number." if pattern.labels
                     else "Fold every tab back and glue it behind the edge that fits.")
    if pattern.untabbed or not pattern.tab:
        lines.append("Join edges that have no tab with tape on the inside.")
    y -= 3
    for text in lines:
        out.append(_text(margin + 1j * y, 4, text))
        y -= 7
    y -= 6
    ticks = [f"{_path([margin + x + 1j * y, margin + x + 1j * (y + (4 if x % 50 == 0 else 2))], False)} S"
             for x in range(0, 101, 10)]
    out += ["[] 0 d 0 G 0.2 w", f"{_path([margin + 1j * y, margin + 100 + 1j * y], False)} S", *ticks,
            _text(margin + 1j * (y - 6), 4, "This line has to measure 100 mm on paper.")]
    return "\n".join(out)


def _image(picture):
    """The texture as a PDF picture. JPEG keeps large photos small, plain compression keeps small art exact."""
    if picture.width * picture.height <= 512 * 512:
        return zlib.compress(picture.tobytes(), 9), "/FlateDecode"
    data = io.BytesIO()
    picture.save(data, "JPEG", quality=92, subsampling=0)
    return data.getvalue(), "/DCTDecode"


def write(pattern, pages, up, colored, picture, paper, margin, path):
    """Save the PDF."""
    width, height = paper
    drawings = [[] for _ in range(pages)]
    for index, (page, turn, move) in enumerate(pattern.places):
        move += complex(margin, margin)
        place = f"{turn.real:.6f} {turn.imag:.6f} {-turn.imag:.6f} {turn.real:.6f} {_xy(move)} cm"
        drawings[page].append(f"q {place}\n{_piece(pattern, index, colored, picture is not None)}\nQ")
    contents = [_guide(pattern, pages, paper, margin)]
    for number, drawing in enumerate(drawings, 1):
        foot = _text(margin + 1j * max(margin - 5, 2), 3, f"{number} / {pages}")
        contents.append("\n".join(drawing + ["0.2 g", foot]))

    objects = [b"<< /Type /Catalog /Pages 2 0 R >>", b"",
               b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
               b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>"]
    space = (width - 2 * margin, height - margin - 8 - 124)
    model = _picture(pattern.model, up, colored, picture, *(round(v * 12) // 2 * 2 for v in space))
    pictures = {"M": model} if picture is None else {"M": model, "P": picture}
    names = ""
    for name, pixels in pictures.items():
        data, method = _image(pixels)
        objects.append(f"<< /Type /XObject /Subtype /Image /Width {pixels.width} /Height {pixels.height} "
                       f"/ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter {method} /Length {len(data)} >>\n"
                       "stream\n".encode() + data + b"\nendstream")
        names += f"/{name} {len(objects)} 0 R "
    kids = []
    for content in contents:
        data = zlib.compress(f"{POINT:.6f} 0 0 {POINT:.6f} 0 0 cm\n{content}".encode("ascii"), 9)
        objects.append(f"<< /Filter /FlateDecode /Length {len(data)} >>\nstream\n".encode() + data + b"\nendstream")
        objects.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {width * POINT:.2f} {height * POINT:.2f}] "
                       f"/Contents {len(objects)} 0 R "
                       f"/Resources << /Font << /F 3 0 R /B 4 0 R >> /XObject << {names}>> >> >>".encode())
        kids.append(f"{len(objects)} 0 R")
    objects[1] = f"<< /Type /Pages /Count {len(kids)} /Kids [{' '.join(kids)}] >>".encode()

    data, starts = b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n", []
    for number, body in enumerate(objects, 1):
        starts.append(len(data))
        data += f"{number} 0 obj\n".encode() + body + b"\nendobj\n"
    table = "".join(f"{start:010d} 00000 n \n" for start in starts)
    data += (f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n{table}trailer\n"
             f"<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{len(data)}\n%%EOF\n").encode()
    with open(path, "wb") as f:
        f.write(data)
