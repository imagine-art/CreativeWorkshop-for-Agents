"""Interlocking jigsaw cuts: one wavy line with a knob per piece side, shared by the two pieces it parts."""
import io
import json
import random
import zipfile

from PIL import Image, ImageDraw

SMALLEST = 10.0                # millimetres; smaller knobs snap off
LONGEST_SIDE = 1.5             # a piece may be this much longer than it is wide before knobs distort
TALLEST = 1500                 # millimetres
PREVIEW = (900, 1600)          # shortest and longest allowed long side, in pixels
SOFT = 150                     # dots per inch below which a print looks blurred

# Four Bezier curves from one corner to the next: (along the side, out of the side).
KNOB = (((0.20, 0.00), (0.48, 0.00), (0.40, 0.10)),
        ((0.30, 0.18), (0.36, 0.27), (0.50, 0.27)),
        ((0.64, 0.27), (0.70, 0.18), (0.60, 0.10)),
        ((0.52, 0.00), (0.80, 0.00), (1.00, 0.00)))


class Unsuitable(ValueError):
    def __init__(self, message, fix):
        super().__init__(message)
        self.fix = fix


def _side(rng, depth):
    """One knob, pointing to either side, shifted and sized a little differently each time."""
    way = rng.choice((-1, 1))
    shift, size = rng.uniform(-0.04, 0.04), rng.uniform(0.9, 1.04)

    def bend(u, v):
        # Only the knob moves along the side; the two ends stay on the corners.
        return u + shift * (1 if 0.25 < u < 0.75 else 0), v * depth * size * way

    return [[bend(*point) for point in curve] for curve in KNOB]


def cut_lines(width, height, columns, rows, variation):
    """Inner cut lines, each [start, (control, control, end), ...] in millimetres."""
    rng = random.Random(variation)
    across, down = width / columns, height / rows
    depth = min(across, down)
    lines = []
    for row in range(1, rows):
        y, line = row * down, [(0.0, row * down)]
        for column in range(columns):
            line += [tuple(((column + u) * across, y + v) for u, v in curve) for curve in _side(rng, depth)]
        lines.append(line)
    for column in range(1, columns):
        x, line = column * across, [(column * across, 0.0)]
        for row in range(rows):
            line += [tuple((x + v, (row + u) * down) for u, v in curve) for curve in _side(rng, depth)]
        lines.append(line)
    return lines


def flatten(line, steps):
    """The cut line as straight pieces."""
    points = [line[0]]
    for c1, c2, end in line[1:]:
        start = points[-1]
        for i in range(1, steps + 1):
            t = i / steps
            weights = ((1 - t) ** 3, 3 * t * (1 - t) ** 2, 3 * t * t * (1 - t), t ** 3)
            points.append(tuple(sum(w * p[axis] for w, p in zip(weights, (start, c1, c2, end))) for axis in (0, 1)))
    return points


def _number(value):
    return f"{value:.3f}".rstrip("0").rstrip(".")


def _svg(lines, width, height):
    def pair(point):
        return f"{_number(point[0])},{_number(point[1])}"

    w, h = _number(width), _number(height)
    paths = "".join(
        f'<path d="M{pair(line[0])}' + "".join(" C" + " ".join(map(pair, curve)) for curve in line[1:]) + '"/>\n'
        for line in lines)
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}mm" height="{h}mm" viewBox="0 0 {w} {h}">\n'
            f'<g fill="none" stroke="#ff0000" stroke-width="0.1">\n'
            f'<rect x="0" y="0" width="{w}" height="{h}"/>\n{paths}</g>\n</svg>\n')


def _preview(picture, lines, width):
    long_side = max(picture.size)
    scale = min(max(long_side, PREVIEW[0]), PREVIEW[1]) / long_side
    preview = picture.resize((max(1, round(picture.width * scale)), max(1, round(picture.height * scale))),
                             Image.Resampling.LANCZOS)
    scale = preview.width / width
    thick = max(1, round(preview.width / 800))
    draw = ImageDraw.Draw(preview)
    for line in lines:
        points = [(x * scale, y * scale) for x, y in flatten(line, 16)]
        # Dark under light, so the cut shows on any picture.
        draw.line(points, fill=(30, 30, 30), width=thick * 3, joint="curve")
        draw.line(points, fill=(255, 255, 255), width=thick, joint="curve")
    draw.rectangle((0, 0, preview.width - 1, preview.height - 1), outline=(30, 30, 30), width=thick * 2)
    return preview


def _png(image, **options):
    held = io.BytesIO()
    image.save(held, "PNG", **options)
    return held.getvalue()


def write(picture, settings, out):
    """Write the puzzle ZIP for an upright RGB picture and return the report."""
    columns, rows, width = settings["columns"], settings["rows"], settings["width"]
    height = width * picture.height / picture.width
    across, down = width / columns, height / rows
    if height > TALLEST:
        raise Unsuitable(f"at {width} mm wide the puzzle would be {height:.0f} mm tall",
                         "choose a smaller 'width'")
    if min(across, down) < SMALLEST:
        raise Unsuitable(f"pieces would be {across:.1f} by {down:.1f} mm, under {SMALLEST:g} mm",
                         "use fewer 'columns' and 'rows', or a larger 'width'")
    if max(across, down) / min(across, down) > LONGEST_SIDE:
        raise Unsuitable(f"pieces would be {across:.1f} by {down:.1f} mm, too long and thin to interlock",
                         "change 'columns' or 'rows' so the pieces are nearly square")
    lines = cut_lines(width, height, columns, rows, settings["variation"])
    dpi = picture.width / (width / 25.4)
    report = {"pieces": columns * rows, "columns": columns, "rows": rows, "width_mm": width,
              "height_mm": round(height, 2), "piece_mm": [round(across, 2), round(down, 2)], "dpi": round(dpi, 1),
              "sharp_enough": dpi >= SOFT}
    profile = picture.info.get("icc_profile")
    files = {"cuts.svg": _svg(lines, width, height).encode(),
             "picture.png": _png(picture, dpi=(dpi, dpi), icc_profile=profile),
             "preview.png": _png(_preview(picture, lines, width), icc_profile=profile),
             "report.json": json.dumps(report, indent=2).encode()}
    with zipfile.ZipFile(out, "w") as archive:
        for name, data in files.items():
            # A fixed date keeps the same request giving the same bytes.
            packed = zipfile.ZIP_STORED if name.endswith(".png") else zipfile.ZIP_DEFLATED      # PNG is compressed
            archive.writestr(zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0)), data, packed)
    return report
