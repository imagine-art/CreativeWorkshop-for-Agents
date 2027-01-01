"""Provider tests for svglib adapter."""
import base64
from io import BytesIO
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
import zlib
from unittest.mock import patch

from PIL import Image, ImageColor
from reportlab.pdfgen import textobject

from svglib.svglib import svg2rlg

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
ADAPTER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "adapter.py")
SVG = os.path.join(ROOT, "conformance", "fixtures", "vector", "mark.svg")

ORIGINAL_FORMAT = textobject.PDFTextObject._formatText
sys.path.insert(0, os.path.dirname(ADAPTER))
import adapter  # noqa: E402


class SvglibTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def call(self, *requests):
        lines = "".join(json.dumps({"jsonrpc": "2.0", "id": i, **r}) + "\n" for i, r in enumerate(requests))
        env = {**os.environ, "PYTHONUTF8": "1"}
        out = subprocess.run([sys.executable, "-I", "-X", "utf8", ADAPTER], input=lines, capture_output=True,
                             text=True, encoding="utf-8", env=env).stdout
        return [json.loads(line) for line in out.splitlines()]

    def test_converts_svg_to_pdf(self):
        doc = self.call({"method": "invoke", "params": {
            "capability": "vector.convert.pdf@1", "settings": {},
            "inputs": {"vector": {"path": SVG, "format": "svg"}}, "output_dir": self.tmp,
        }})[0]["result"]["outputs"]["document"]
        with open(doc["path"], "rb") as f:
            self.assertTrue(f.read(5).startswith(b"%PDF-"))
        self.assertGreater(doc["props"]["bytes"], 100)

    def convert_text(self, svg):
        path = os.path.join(self.tmp, "in.svg")
        with open(path, "w", encoding="utf-8") as f:
            f.write(svg)
        return self.call({"method": "invoke", "params": {
            "capability": "vector.convert.pdf@1", "settings": {},
            "inputs": {"vector": {"path": path, "format": "svg"}}, "output_dir": self.tmp,
        }})[0]

    def test_artwork_the_pdf_would_lose_is_refused(self):
        svg = ('<svg xmlns="http://www.w3.org/2000/svg" width="20" height="20">'
               '<defs><{0} id="a"{1}>{2}</{0}></defs><path d="M0 0H20V20z" {3}/></svg>')
        box = '<rect width="20" height="20" fill="#fff"/>'
        for tag, attrs, inside, use, fix in (
            ("marker", "", "<path d='M0 0L9 5L0 9z'/>", 'marker-end="url(#a)"', "vector.svg.normalize"),
            ("marker", "", "<path d='M0 0L9 5L0 9z'/>", "style=\"marker-end:url('#a')\"", "vector.svg.normalize"),
            ("pattern", ' width="5" height="5"', box, 'fill="url(#a)"', "vector.render.raster"),
            ("mask", "", '<circle r="5" fill="#fff"/>', 'mask="url(#a)"', "vector.render.raster"),
            ("mask", "", '<rect width="9" height="20" fill="#fff"/>', 'mask="url(#a)"', "vector.render.raster"),
            ("mask", "", box.replace("#fff", "black"), 'mask="url(#a)"', "vector.render.raster"),
            ("mask", "", box.replace("/>", ' opacity="0"/>'), 'mask="url(#a)"', "vector.render.raster"),
            ("mask", ' width="50%"', box, 'mask="url(#a)"', "vector.render.raster"),
        ):
            message = self.convert_text(svg.format(tag, attrs, inside, use)).get("error", {}).get("message", "")
            self.assertIn(fix, message, (tag, use))
        full = ' maskUnits="userSpaceOnUse" x="0" y="0" width="20" height="20"'
        self.assertIn("result", self.convert_text(svg.format("mask", full, box, 'mask="url(#a)"')))
        for tag, inside, use in (("mask", box, 'mask="url(#a)"'), ("pattern", box, 'fill="red"'),
                                 ("clipPath", '<circle r="5"/>', 'clip-path="url(#a)"')):
            self.assertIn("result", self.convert_text(svg.format(tag, "", inside, use)), tag)

    GRADIENT = ('<linearGradient id="g"><stop stop-color="#ff0"/><stop offset="1" stop-color="#808"/></linearGradient>'
                '<linearGradient id="fade"><stop stop-color="#ff0"/><stop offset="1" stop-color="#808" stop-opacity="0"/></linearGradient>'
                '<clipPath id="c"><circle cx="50" cy="50" r="30"/></clipPath>')

    def drawn(self, artwork):
        """What the PDF draws, and the rest of the file."""
        svg = ('<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="100" height="100" viewBox="0 0 100 100">'
               f'{self.GRADIENT}{artwork}</svg>')
        response = self.convert_text(svg)
        self.assertIn("result", response, artwork)
        with open(response["result"]["outputs"]["document"]["path"], "rb") as f:
            pdf = f.read()
        streams = [zlib.decompress(base64.a85decode(data.strip().removesuffix(b"~>"))) for data in
                   re.findall(rb"/ASCII85Decode /FlateDecode[^>]*>>\s*stream\r?\n(.*?)endstream", pdf, re.S)]
        page, = [data for data in streams if data.startswith(b"1 0 0 1 0 0 cm")]
        return page.decode("latin-1"), pdf.decode("latin-1")

    def test_a_gradient_follows_the_transform_of_its_shape(self):
        for shape in ('<rect width="50" height="50" {}/>', '<path d="M0 0H50V50" {}/>', '<polyline points="0,0 50,0 50,50" {}/>'):
            page, _ = self.drawn(shape.format('transform="translate(30 20)" fill="url(#g)"'))
            self.assertRegex(page, r"(?s)1 0 0 1 30 20 cm.* W\*? n\s.*sh", shape)
            self.assertNotRegex(page, r"W\*? [fB]", "the shape is painted black before the gradient")

    def test_a_gradient_fills_the_shape_and_not_its_clip_path(self):
        page, _ = self.drawn('<rect x="40" y="10" width="51" height="60" fill="url(#g)" clip-path="url(#c)"/>')
        self.assertRegex(page, r"(?s)80 50 m .* W n\s.*40 10 m 91 10 l .* W n\s.*sh")

    def test_outlines_and_text_have_gradients(self):
        OUTLINE = r"/Pattern CS /Own\d+ SCN"
        for artwork, painted in (
            ('<rect x="9" y="9" width="50" height="50" fill="none" stroke="url(#{})" stroke-width="5"/>', OUTLINE),
            ('<path d="M5 5L50 60" transform="rotate(9)" style="stroke:url(#{});stroke-opacity:.5"/>', OUTLINE),
            ('<polyline points="5,5 50,60 90,5" stroke="url(#{})"/>', OUTLINE),
            ('<text x="5" y="50" fill="url(#{})">Hi</text>', r"7 Tr \(H.*?sh"),
            ('<g fill="url(#{})"><text x="5" y="50" transform="rotate(9)">H<tspan fill="red">i</tspan></text></g>', r"7 Tr \(H.*?sh"),
        ):
            for gradient in ("g", "fade"):
                with self.subTest(artwork=artwork, gradient=gradient):
                    page, pdf = self.drawn(artwork.format(gradient))
                    self.assertEqual(len(re.findall(f"(?s){painted}", page)), 1, page)
                    self.assertEqual("/PatternType 2" in pdf, painted == OUTLINE)
                    self.assertEqual("/Luminosity" in pdf, gradient == "fade")
        page, _ = self.drawn('<line x1="5" y1="50" x2="95" y2="50" stroke="url(#g)"/>')
        self.assertNotIn("SCN", page, "a flat line has no box to stretch the gradient over")
        page, _ = self.drawn('<rect width="50" height="50" stroke="url(#g)" stroke-width="0"/>')
        self.assertNotIn("SCN", page)

    def test_shapes_in_a_faded_group_do_not_show_through_each_other(self):
        two = '<rect width="50" height="50" fill="teal"/><rect x="20" y="20" width="50" height="50" fill="navy"/>'
        for artwork in (f'<g opacity=".5">{two}</g>', f'<style>.a{{opacity:50%}}</style><g class="a" transform="rotate(9)">{two}</g>',
                        f'<defs><g id="u">{two}</g></defs><use xlink:href="#u" opacity=".5"/>',
                        f'<svg width="50" height="50" opacity=".5">{two}</svg>',
                        '<rect x="9" y="9" width="50" height="50" fill="red" stroke="blue" stroke-width="9" opacity=".5"/>'):
            with self.subTest(artwork=artwork):
                page, pdf = self.drawn(artwork)
                self.assertRegex(page, r"/Own\d+ gs /Own\d+ Do")
                self.assertNotRegex(page, r"(?m)^f|\bre [fB]", "a shape is painted outside of the group")
                self.assertEqual(pdf.count("/S /Transparency"), 1)
                self.assertRegex(pdf, r"/CA \.5 /ca \.5")
                self.assertNotIn("gRLs", pdf, "a shape in the group is transparent as well")

    def test_groups_in_groups_and_single_shapes_keep_their_opacity(self):
        _, pdf = self.drawn('<g opacity=".6"><rect width="9" height="9"/><g opacity=".3"><rect width="50" height="50" fill="url(#g)"/></g></g>')
        self.assertEqual(sorted(re.findall(r"/CA (\S+) /ca", pdf)), [".3", ".6"])
        page, pdf = self.drawn('<rect width="50" height="50" fill="red" opacity=".5"/><g opacity="0"><rect width="9" height="9"/></g>')
        self.assertNotIn(" Do", page)    # one shape in one colour needs no group
        self.assertRegex(pdf, r"/ca \.5\b")

    def test_the_gradient_of_a_line_does_not_depend_on_where_the_line_starts(self):
        ends = [re.findall(r"/Coords \[(.*?)\]", self.drawn(f'<line {line} stroke="url(#g)"/>')[1], re.S)
                for line in ('x1="10" y1="10" x2="90" y2="80"', 'x1="90" y1="80" x2="10" y2="10"')]
        self.assertEqual(ends[0], ends[1])
        self.assertTrue(ends[0])

    def test_parts_of_a_text_keep_their_own_fill(self):
        for artwork, gradients, solid in (
            ('<text y="50" fill="url(#g)">a<tspan fill="none">b</tspan></text>', ["a"], []),
            ('<text y="50" fill="url(#g)">a<tspan fill="blue">b</tspan></text>', ["a"], ["b"]),
            ('<text y="50" fill="red">a<tspan fill="url(#g)">b</tspan></text>', ["b"], ["a"]),
            ('<text y="50" fill="url(#g) teal">a</text>', ["a"], []),
            ('<text y="50" fill="url(#missing) teal">a</text>', [], ["a"]),
        ):
            page, _ = self.drawn(artwork)
            self.assertEqual(re.findall(r"7 Tr \((.)\)", page), gradients, artwork)
            self.assertEqual(re.findall(r"Tm \((.)\)", page), solid, artwork)
        _, pdf = self.drawn('<text y="50" fill="url(#g)">a<tspan fill-opacity=".2">b</tspan></text>')
        self.assertRegex(pdf, r"/ca \.2\b")

    def test_text_has_its_outline(self):
        outline = r"0 \.501961 0 RG"
        for artwork, filled, outlined in (
            ('<text y="50" fill="none" stroke="green">a</text>', [], ["a"]),
            ('<text y="50" fill="red" stroke="green" stroke-width="3">a<tspan stroke="none">b</tspan></text>', ["a", "b"], ["a"]),
            ('<g stroke="green"><text y="50" transform="rotate(9)">a</text></g>', ["a"], ["a"]),
            ('<text y="50" stroke="green" stroke-width="0">a</text>', ["a"], []),
            ('<text y="50" stroke="green" fill="url(#g)">a</text>', [], ["a"]),
        ):
            page, _ = self.drawn(artwork + '<text y="90">z</text>')
            self.assertEqual(re.findall(r"Tm \((.)\)", page), filled + ["z"], artwork)
            self.assertEqual(re.findall(r" 1 Tr \((.)\)", page), outlined, artwork)
            self.assertEqual(bool(re.search(outline, page)), bool(outlined), artwork)
        page, pdf = self.drawn('<text y="50" stroke="green" stroke-width="3" stroke-opacity=".3" stroke-dasharray="4 2">a</text>')
        self.assertIn("[4 2] 0 d", page)
        self.assertRegex(page, r"\b3 w\b")
        self.assertRegex(pdf, r"/CA \.3\b")
        for style, limit in (("", "4"), ('stroke-miterlimit="7"', "7"), ('stroke-miterlimit="x"', "4")):
            page, _ = self.drawn(f'<text y="50" stroke="green" {style}>M</text>')
            self.assertIn(f"{limit} M", page)
        # A label with a halo: the outline is below the letters.
        for order, first in (('paint-order="stroke"', True), ('style="paint-order:markers stroke fill"', True), ('paint-order="fill stroke"', False),
                             ("", False)):
            page, _ = self.drawn(f'<text y="50" fill="red" stroke="white" stroke-width="3" {order}>a</text>')
            self.assertEqual(page.index("1 Tr (a)") < page.index("Tm (a)"), first, order)
        for artwork in ('stroke="url(#g)" stroke-opacity="0"', 'stroke="url(#g)" opacity="0"', 'stroke="url(#g)" stroke-width="0"',
                        'stroke="url(#none)"'):
            self.assertNotIn("1 Tr (a)", self.drawn(f'<text y="50" {artwork}>a</text>')[0], artwork)
        page, _ = self.drawn('<linearGradient id="one"><stop stop-color="red"/></linearGradient><text y="50" stroke="url(#one)">a</text>')
        self.assertIn("1 0 0 RG", page)
        svg = f'<svg xmlns="http://www.w3.org/2000/svg" width="50" height="50">{self.GRADIENT}<text y="50" stroke="url(#g)">a</text></svg>'
        self.assertIn("vector.text.to-path", self.convert_text(svg)["error"]["message"])

    def test_sizes_unsized_svg_to_an_outline_that_fades_out(self):
        for gradient in ("g", "fade"):
            props = self.convert_text(f'<svg xmlns="http://www.w3.org/2000/svg">{self.GRADIENT}<rect x="10" y="10" width="50" height="50" fill="none" '
                                      f'stroke="url(#{gradient})" stroke-width="20"/></svg>')["result"]["outputs"]["document"]["props"]
            self.assertEqual((props["width"], props["height"]), (70, 70))
        widths = [self.convert_text(f'<svg xmlns="http://www.w3.org/2000/svg"><text y="50" stroke-width="10" {stroke}>a</text></svg>')
                  ["result"]["outputs"]["document"]["props"]["width"] for stroke in ("", 'stroke="red"')]
        self.assertAlmostEqual(widths[1], widths[0] + 10, 2)

    def test_a_gradient_that_fades_out_affects_only_its_own_shape(self):
        for artwork in ('<rect width="50" height="50" fill="url(#fade)"/>', '<rect x="5" y="5" width="50" height="50" fill="#0f0" stroke="url(#fade)"/>',
                        '<text x="5" y="50" fill="url(#fade)">Hi</text>'):
            page, pdf = self.drawn(artwork + '<circle cx="70" cy="70" r="9" fill="#00f"/>')
            faded, after = page.rsplit("0 0 1 rg", 1)[0], page.rsplit("0 0 1 rg", 1)[1]
            self.assertEqual(len(re.findall(r"/Own\d+ gs", faded)), 1, artwork)
            depth = 0
            for word in faded[faded.index("/Own"):].split():
                depth += (word == "q") - (word == "Q")
                if depth < 0:
                    break
            self.assertLess(depth, 0, "the fading goes on after the shape")
            self.assertNotIn("/Own", after)
            if "#0f0" in artwork:
                self.assertLess(faded.index("0 1 0 rg"), faded.index("/Own"), "the inside of the shape does not fade")

    def test_gradients_in_an_svg_inside_the_svg(self):
        inside = f'<svg xmlns="http://www.w3.org/2000/svg" width="50" height="50">{self.GRADIENT}<circle cx="25" cy="25" r="20" stroke="url(#g)"/></svg>'
        with open(os.path.join(self.tmp, "inside.svg"), "w", encoding="utf-8") as f:
            f.write(inside)
        page, _ = self.drawn('<image width="50" height="50" xlink:href="inside.svg"/>')
        self.assertIn("SCN", page)

    def test_pictures_keep_their_transparency(self):
        picture = BytesIO()
        Image.new("RGBA", (4, 4), (255, 0, 0, 90)).save(picture, "PNG")
        data = base64.b64encode(picture.getvalue()).decode()
        _, pdf = self.drawn(f'<image width="50" height="50" xlink:href="data:image/png;base64,{data}"/>')
        self.assertIn("/SMask", pdf)

    def test_pictures_look_as_in_a_browser(self):
        def saved(image, kind, **options):
            data = BytesIO()
            image.save(data, kind, **options)
            return data.getvalue()

        halves = Image.new("RGB", (32, 16), "blue")
        halves.paste("red", (0, 0, 16, 16))
        turned = Image.Exif()
        turned[0x0112] = 6                  # a phone photo: turn it to the right to look at it
        upright = [(16, 32), "red", "blue"]
        for name, data, shown in (
                ("photo.jpg", saved(halves, "JPEG", quality=95, exif=turned), upright),
                ("photo.webp", saved(halves, "WEBP", lossless=True, exif=turned), upright),
                ("drawing.webp", saved(halves, "WEBP", lossless=True), [(32, 16), "red", "blue"]),
                ("drawing.gif", saved(halves, "GIF"), [(32, 16), "red", "blue"]),
                ("deep.png", saved(Image.new("I;16", (32, 16), 0x8000), "PNG"), [(32, 16), "#808080", "#808080"])):
            with open(os.path.join(self.tmp, name), "wb") as f:
                f.write(data)
            embedded = f"data:image/{name.split('.')[1].replace('jpg', 'jpeg')};base64,{base64.b64encode(data).decode()}"
            for link in (name, embedded):
                with self.subTest(link=link[:40]):
                    size, *colours = self.picture(link)
                    self.assertEqual(size, shown[0])
                    for colour, wanted in zip(colours, shown[1:]):
                        self.assertLess(max(abs(a - b) for a, b in zip(colour, ImageColor.getrgb(wanted))), 6)

        cut = base64.b64encode(saved(Image.effect_noise((64, 64), 60), "JPEG")[:-900]).decode()
        with self.assertRaises(OSError):
            self.picture(f"data:image/jpeg;base64,{cut}")

    def picture(self, link):
        """The size of the picture that the PDF draws, and its colours at the top left and the bottom right."""
        path = os.path.join(self.tmp, "in.svg")
        with open(path, "w", encoding="utf-8") as f:
            f.write(f'<svg xmlns="http://www.w3.org/2000/svg" width="50" height="50"><image width="50" height="50" href="{link}"/></svg>')
        with patch.object(adapter.Canvas, "drawImage") as draw:
            adapter.convert_pdf(path, {}, self.tmp)
        draw.assert_called_once()
        reader = adapter.ImageReader(draw.call_args.args[0])
        data = reader.getRGBData()
        image = Image.frombytes(reader.mode, reader.getSize(), data).convert("RGB")
        return image.size, image.getpixel((2, 2)), image.getpixel((image.width - 3, image.height - 3))

    def test_effects_the_pdf_would_lose_are_refused(self):
        blur = '<filter id="f"><feGaussianBlur {}stdDeviation="3"/></filter>'
        box = '<rect width="20" height="20" {}/>'
        for artwork, name in (
            (blur.format("") + box.format('filter="url(#f)"'), "filter"),
            (blur.format("") + box.format("style=\"filter:url('#f')\""), "filter"),
            (box.format('style="filter: blur(2px)"'), "filter"),
            (box.format('filter="drop-shadow(1px 1px 2px red)"'), "filter"),
            (blur.format("") + f'<g style="filter:url(#f)">{box.format("")}</g>', "filter"),
            ("<style>.a{mix-blend-mode:multiply}</style>" + box.format('class="a"'), "mix-blend-mode"),
        ):
            svg = f'<svg xmlns="http://www.w3.org/2000/svg" width="50" height="50">{artwork}</svg>'
            message = self.convert_text(svg).get("error", {}).get("message", "")
            self.assertIn(f"cannot show this SVG's {name} correctly", message, artwork)
        identity = ('<filter id="f"><feFlood flood-opacity="0" result="BackgroundImageFix"/>'
                    '<feBlend in="SourceGraphic" in2="BackgroundImageFix" mode="normal"/></filter>')
        for artwork in (blur.format("") + box.format(""), identity + box.format('filter="url(#f)"'),
                        box.format('style="filter:none;mix-blend-mode:normal"'), box.format('aria-label="css filter: blur(3px)"'),
                        "<style>/* filter:blur(2px) */ .a{mix-blend-mode:multiply}</style>" + box.format('class="b"'),
                        '<g display="none">' + box.format('style="filter:blur(2px)"') + "</g>"):
            self.drawn(artwork)

    def test_rejects_filters_that_can_change_or_remove_artwork(self):
        svg = ('<svg xmlns="http://www.w3.org/2000/svg" width="50" height="50" {}>'
               '<defs><filter id="f">{}</filter></defs><rect width="50" height="50" fill="red" {}/></svg>')
        for steps in ('<feComposite in="SourceGraphic" in2="SourceGraphic" operator="out"/>',
                      '<feBlend in="SourceGraphic" in2="SourceGraphic" mode="multiply"/>',
                      '<feGaussianBlur in="BackgroundImageFix" stdDeviation="3"/>',
                      '<feFlood flood-opacity="0"/>'):
            with self.subTest(steps=steps):
                result = self.convert_text(svg.format("", steps, 'filter="url(#f)"'))
                self.assertIn("vector.render.raster", result["error"]["message"])
        for attr in ('filter="url(#f)"', 'style="filter:blur(2px)"', 'style="mix-blend-mode:multiply"'):
            with self.subTest(root=attr):
                result = self.convert_text(svg.format(attr, '<feGaussianBlur stdDeviation="3"/>', ""))
                self.assertIn("vector.render.raster", result["error"]["message"])

    def test_import_does_not_change_reportlab(self):
        self.assertIs(textobject.PDFTextObject._formatText, ORIGINAL_FORMAT)

    def test_rejected_glyphs_do_not_leak_into_the_next_file(self):
        src = os.path.join(self.tmp, "text.svg")
        out = os.path.join(self.tmp, "vector.pdf")
        template = '<svg xmlns="http://www.w3.org/2000/svg" width="200" height="50"><text x="5" y="30">%s</text></svg>'
        with open(out, "wb") as f:
            f.write(b"previous PDF")
        with open(src, "w", encoding="utf-8") as f:
            f.write(template % "price \u20b9")
        with self.assertRaisesRegex(ValueError, "cannot draw"):
            adapter.convert_pdf(src, {}, self.tmp)
        with open(out, "rb") as f:
            self.assertEqual(f.read(32), b"previous PDF")
        self.assertIs(textobject.PDFTextObject._formatText, ORIGINAL_FORMAT)
        with open(src, "w", encoding="utf-8") as f:
            f.write(template % "price 25")
        adapter.convert_pdf(src, {}, self.tmp)
        with open(out, "rb") as f:
            self.assertTrue(f.read(5).startswith(b"%PDF-"))
        self.assertIs(textobject.PDFTextObject._formatText, ORIGINAL_FORMAT)

    def test_characters_the_font_lacks_are_refused(self):
        svg = '<svg xmlns="http://www.w3.org/2000/svg" width="200" height="50"><text x="5" y="30">%s</text></svg>'
        self.assertIn("cannot draw these characters: '\u0141\u20b9'", self.convert_text(svg % "\u20b9 \u0141")["error"]["message"])
        self.assertIn("result", self.convert_text(svg % "Caf\u00e9 \u20ac9 \u2013 \u25a0 a\u202fb\u200b"))

    def test_sizes_unsized_svg_to_its_content(self):
        rect = '<rect x="10" y="10" width="200" height="100"/>'
        for attrs, size in (("", (210, 110)), ('width="200"', (150, 82.5)), ('height="100"', (157.5, 75))):
            doc = self.convert_text(f'<svg xmlns="http://www.w3.org/2000/svg" {attrs}>{rect}</svg>')
            props = doc["result"]["outputs"]["document"]["props"]
            self.assertEqual((props["width"], props["height"]), size, attrs)

    def test_keeps_negative_coordinates_on_the_page(self):
        # Check the artwork's position too. A correctly sized page can still be blank.
        for attrs, shape, size, bounds in (
            ("", '<circle r="25"/>', (50, 50), (0, 0, 50, 50)),
            ("", '<rect width="20" height="40" transform="rotate(90)"/>', (40, 20), (0, 0, 40, 20)),
            ('width="120"', '<rect x="20" y="-30" width="60" height="80"/>', (90, 60), (15, 0, 60, 60)),
            ('height="200"', '<rect x="-20" y="30" width="60" height="80"/>', (45, 150), (0, 67.5, 45, 127.5)),
        ):
            with self.subTest(attrs=attrs, shape=shape):
                svg = f'<svg xmlns="http://www.w3.org/2000/svg" {attrs}>{shape}</svg>'
                drawing = svg2rlg(BytesIO(svg.encode()))
                adapter._size_to_content(drawing)
                self.assertEqual((round(drawing.width, 2), round(drawing.height, 2)), size)
                self.assertEqual(tuple(round(n, 2) for n in drawing.getBounds()), bounds)

    def test_includes_stroke_width_before_scaling(self):
        svg = ('<svg xmlns="http://www.w3.org/2000/svg"><g transform="scale(2)">'
               '<line x1="50" stroke="black" stroke-linecap="round" stroke-width="4"/></g></svg>')
        doc = self.convert_text(svg)["result"]["outputs"]["document"]
        self.assertEqual((doc["props"]["width"], doc["props"]["height"]), (108, 8))

    def test_rejects_unsized_svg_with_nothing_to_size_from(self):
        response = self.convert_text('<svg xmlns="http://www.w3.org/2000/svg"/>')
        self.assertIn("no size", response["error"]["message"])

    def test_sizes_percentage_svg_from_its_viewbox(self):
        path = os.path.join(self.tmp, "in.svg")
        with open(path, "w", encoding="utf-8") as f:
            f.write('<svg xmlns="http://www.w3.org/2000/svg" width="100%" height="100%" viewBox="0 0 400 200">'
                    '<rect width="400" height="200"/></svg>')
        props = self.call({"method": "invoke", "params": {
            "capability": "vector.convert.pdf@1", "settings": {},
            "inputs": {"vector": {"path": path, "format": "svg"}}, "output_dir": self.tmp,
        }})[0]["result"]["outputs"]["document"]["props"]
        self.assertEqual((props["width"], props["height"]), (300, 150))


    def test_the_same_input_gives_the_same_pdf(self):
        pdfs = []
        for _ in range(2):
            reply = self.call({"method": "invoke", "params": {
                "capability": "vector.convert.pdf@1", "settings": {},
                "inputs": {"vector": {"path": SVG, "format": "svg"}}, "output_dir": tempfile.mkdtemp(dir=self.tmp)}})[0]
            with open(reply["result"]["outputs"]["document"]["path"], "rb") as f:
                pdfs.append(f.read())
        self.assertEqual(pdfs[0], pdfs[1])


if __name__ == "__main__":
    unittest.main()
