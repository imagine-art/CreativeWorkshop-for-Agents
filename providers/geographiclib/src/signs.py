"""Names, numbers and vehicles as small pictures, painted by resvg."""
import io
import math

import resvg_py
from PIL import Image

BOX = 'fill="none" stroke="#fff" stroke-width="7" stroke-linecap="round" stroke-linejoin="round"'
ICONS = {       # white, inside a circle around 0, 0 with a radius of 50
    "car": '<path fill="#fff" fill-rule="evenodd" d="M-32 14V0q0-6 6-7l5-1 8-12q2-3 6-3H8q4 0 6 3l9 12 5 1q5 1 5 7v14zM-13-8H-2v-9h-5zM5-8h11l-6-9H5z"/><circle cx="-17" cy="14" r="9" fill="#fff"/><circle cx="18" cy="14" r="9" fill="#fff"/>',
    "bus": '<path fill="#fff" fill-rule="evenodd" d="M-33-14q0-7 7-7h52q7 0 7 7v28h-66zM-26-14v12h13v-12zM-7-14v12H6v-12zM12-14v12h14v-12z"/><circle cx="-17" cy="15" r="8" fill="#fff"/><circle cx="18" cy="15" r="8" fill="#fff"/>',
    "train": '<path fill="#fff" fill-rule="evenodd" d="M-20-22q0-9 9-9h22q9 0 9 9v31q0 9-9 9h-22q-9 0-9-9zM-13-21V-5h26v-16zM-11 8a4 4 0 1 0 .1 0zM11 8a4 4 0 1 0 .1 0z"/>' + f'<path {BOX} d="M-11 22l-8 10M11 22l8 10"/>',
    "ship": '<path fill="#fff" d="M-34 6h68l-10 20h-48zM-20 2v-14h34l8 14zM-8-16v-14H4v14z"/>',
    "bike": f'<circle cx="-19" cy="11" r="13" {BOX}/><circle cx="19" cy="11" r="13" {BOX}/><path {BOX} d="M-19 11l9-21h20L0 11-10-10M10-10l9 21M-15-17h9M7-19h9"/>',
    "walk": f'<circle cx="3" cy="-28" r="7" fill="#fff"/><path {BOX} d="M1-15l-3 21 12 10 3 15M-2 6l-7 13-9 9M1-15l-12 7-3 11M1-15l9 11 11 3"/>',
}
PLANE = "M50 0C50-4 44-6 36-6L14-6-8-42-19-42-7-6-30-6-39-17-47-17-41 0-47 17-39 17-30 6-7 6-19 42-8 42 14 6 36 6C44 6 50 4 50 0Z"


def paint(width, height, inside):
    drawn = resvg_py.svg_to_bytes(svg_string=f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">{inside}</svg>', skip_system_fonts=True)
    with Image.open(io.BytesIO(bytes(drawn))) as image:
        return image.convert("RGBA")


def words(writer, text, size, colour, halo, weight=600):
    """A line of text with an edge that keeps it readable on the map."""
    wide, path = writer.write(text, size, weight)
    edge = size * 0.16
    width, height = math.ceil(wide + 2 * edge), math.ceil(size * 1.5)
    return paint(width, height, f'<g transform="translate({edge:.2f} {size * 1.08:.2f})"><path d="{path}" fill="none" stroke="{halo}" stroke-width="{2 * edge:.2f}" stroke-linejoin="round"/><path d="{path}" fill="{colour}"/></g>')


def vehicle(way, size, x, y, angle, colour):
    """(picture, left, top) of a vehicle whose middle is at x, y. A plane turns with its way, and the others stand upright in a circle."""
    side = math.ceil(size * 1.3)
    left, top = math.floor(x - side / 2), math.floor(y - side / 2)
    place = f'translate({x - left:.3f} {y - top:.3f}) scale({size / 100:.5f})'
    if way == "plane":
        inside = f'<path transform="{place} rotate({angle:.2f})" d="{PLANE}" fill="{colour}" stroke="#fff" stroke-width="12" stroke-linejoin="round" paint-order="stroke"/>'
    else:
        inside = f'<g transform="{place}"><circle r="50" fill="{colour}" stroke="#fff" stroke-width="6"/>{ICONS[way]}</g>'
    return paint(side, side, inside), left, top
