"""Outlines and a canvas. Skia joins the outlines and resvg paints them; neither needs a screen or a graphics driver."""
import io

import resvg_py
from pathops import Path, PathOp, PathVerb, op
from PIL import Image

WHITE = (255, 255, 255)
LETTERS = {PathVerb.MOVE: "M", PathVerb.LINE: "L", PathVerb.QUAD: "Q", PathVerb.CUBIC: "C", PathVerb.CLOSE: "Z"}


def closed(points):
    out = Path()
    out.moveTo(*points[0])
    for point in points[1:]:
        out.lineTo(*point)
    out.close()
    return out


def rectangle(left, top, right, bottom):
    return closed([(left, top), (right, top), (right, bottom), (left, bottom)])


def circle(x, y, radius):
    """Four curves, which differ from a circle by less than 0.03% of the radius."""
    bow = radius * 0.5522847498
    out = Path()
    out.moveTo(x + radius, y)
    out.cubicTo(x + radius, y + bow, x + bow, y + radius, x, y + radius)
    out.cubicTo(x - bow, y + radius, x - radius, y + bow, x - radius, y)
    out.cubicTo(x - radius, y - bow, x - bow, y - radius, x, y - radius)
    out.cubicTo(x + bow, y - radius, x + radius, y - bow, x + radius, y)
    out.close()
    return out


def joined(shape, *others):
    """One outline around all of these, without the lines where they overlap."""
    for other in others:        # one at a time: together, outlines that run in opposite directions would cut each other
        shape = op(shape, other, PathOp.UNION)
    return shape


def _data(path):
    return "".join(LETTERS[verb] + " ".join(f"{value:.2f}" for point in points for value in point) for verb, points in path)


def _hex(colour):
    return "#%02x%02x%02x" % tuple(colour)


class Canvas:
    """Pictures first, then outlines above them."""

    def __init__(self, width, height, colour):
        self.page, self.shapes, self.clips = Image.new("RGB", (width, height), colour), [], 0

    def picture(self, image, cut, box):
        """The part `cut` of a picture, in whole pixels of the page."""
        left, top, right, bottom = (round(side) for side in box)
        cut = (max(0, cut[0]), max(0, cut[1]), min(image.width, cut[2]), min(image.height, cut[3]))
        self.page.paste(image.resize((right - left, bottom - top), Image.Resampling.LANCZOS, box=cut), (left, top))

    def fill(self, path, colour):
        self.shapes.append(f'<path d="{_data(path)}" fill="{_hex(colour)}"/>')

    def line(self, path, colour, width, dashes=None):
        dashed = f' stroke-dasharray="{dashes[0]:.2f} {dashes[1]:.2f}"' if dashes else ""
        self.shapes.append(f'<path d="{_data(path)}" fill="none" stroke="{_hex(colour)}" stroke-width="{width:.2f}" stroke-linejoin="round" stroke-linecap="round"{dashed}/>')

    def inside(self, box):
        """What follows is only seen inside this box, until `end`."""
        self.clips += 1
        self.shapes.append(f'<clipPath id="c{self.clips}"><path d="{_data(rectangle(*box))}"/></clipPath><g clip-path="url(#c{self.clips})">')

    def turned(self, degrees, x, y):
        self.shapes.append(f'<g transform="rotate({degrees} {x:.2f} {y:.2f})">')

    def end(self):
        self.shapes.append("</g>")

    def finished(self):
        if self.shapes:
            size = f'width="{self.page.width}" height="{self.page.height}"'
            drawn = resvg_py.svg_to_bytes(svg_string=f'<svg xmlns="http://www.w3.org/2000/svg" {size}>{"".join(self.shapes)}</svg>', skip_system_fonts=True)
            with Image.open(io.BytesIO(bytes(drawn))) as layer:
                layer = layer.convert("RGBA")
                self.page.paste(layer, (0, 0), layer)
        return self.page
