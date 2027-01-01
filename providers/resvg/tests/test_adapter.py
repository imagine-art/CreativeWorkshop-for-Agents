"""Provider tests for resvg adapter."""
import base64
import gzip
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
import xml.etree.ElementTree as ET

from PIL import Image, ImageColor

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
ADAPTER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "adapter.py")
SVG = os.path.join(ROOT, "conformance", "fixtures", "vector", "mark.svg")
SPACE = "{http://www.w3.org/2000/svg}"


class ResvgTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def call(self, *requests):
        lines = "".join(json.dumps({"jsonrpc": "2.0", "id": i, **r}) + "\n" for i, r in enumerate(requests))
        env = {**os.environ, "PYTHONUTF8": "1"}
        out = subprocess.run([sys.executable, "-I", "-X", "utf8", ADAPTER], input=lines, capture_output=True, text=True,
                             encoding="utf-8", env=env).stdout
        return [json.loads(line) for line in out.splitlines()]

    def test_render_svg_at_custom_width(self):
        res = self.call({"method": "invoke", "params": {
            "capability": "vector.render.raster@1", "settings": {"width": 256, "height": 0, "zoom": 1.0},
            "inputs": {"vector": {"path": SVG, "format": "svg"}}, "output_dir": self.tmp,
        }})[0]["result"]["outputs"]["image"]
        self.assertEqual((res["props"]["width"], res["props"]["height"]), (256, 256))
        with open(res["path"], "rb") as f:
            self.assertTrue(f.read(8) == b"\x89PNG\r\n\x1a\n")

    def test_render_svg_sized_in_physical_units(self):
        svg = os.path.join(self.tmp, "units.svg")
        with open(svg, "w", encoding="utf-8") as f:
            f.write('<svg xmlns="http://www.w3.org/2000/svg" width="1in" height="72pt"/>')
        res = self.call({"method": "invoke", "params": {
            "capability": "vector.render.raster@1", "settings": {},
            "inputs": {"vector": {"path": svg, "format": "svg"}}, "output_dir": self.tmp,
        }})[0]["result"]["outputs"]["image"]
        self.assertEqual((res["props"]["width"], res["props"]["height"]), (96, 96))

    def test_svg_in_other_encodings(self):
        drawing = ('<svg xmlns="http://www.w3.org/2000/svg" width="20" height="10"><title>Caf\u00e9</title>'
                   '<style>:root{--c:#0000ff}</style><rect id="caf\u00e9" width="20" height="10" fill="var(--c)"/></svg>')
        plain = os.path.join(self.tmp, "plain.svg")
        with open(plain, "w", encoding="utf-8") as f:
            f.write(drawing)
        path = os.path.join(self.tmp, "encoded.svg")

        def run(capability, source):
            res = self.call({"method": "invoke", "params": {"capability": capability, "settings": {},
                                                            "inputs": {"vector": {"path": source}}, "output_dir": self.tmp}})[0]
            self.assertIn("result", res, res)
            (out,) = res["result"]["outputs"].values()
            with open(out["path"], "rb") as f:
                return f.read()

        for capability in ("vector.render.raster@1", "vector.svg.normalize@1", "vector.text.to-path@1"):
            expected = run(capability, plain)
            for encoding, name in (("utf-16", "UTF-16"), ("utf-16-le", "UTF-16"), ("utf-16-be", None), ("iso8859-1", "ISO-8859-1"),
                                   ("cp1252", "windows-1252"), ("utf-8-sig", "UTF-8")):
                with self.subTest(capability=capability, encoding=encoding):
                    declaration = f'<?xml version="1.0" encoding="{name}"?>\n' if name else ""
                    with open(path, "wb") as f:
                        f.write((declaration + drawing).encode(encoding))
                    self.assertEqual(run(capability, path), expected)
        self.assertEqual([name for name in os.listdir(self.tmp) if name.startswith("tmp")], [])      # no copy is left behind

    def test_shift_jis_link_warnings_use_the_original_folder(self):
        folder = tempfile.mkdtemp(dir=self.tmp)
        source = os.path.join(folder, "label.svg")
        with open(source, "w", encoding="shift_jis") as f:
            f.write('<?xml version="1.0" encoding="Shift_JIS"?>'
                    '<svg xmlns="http://www.w3.org/2000/svg" width="30" height="20">'
                    '<title>日本語</title><rect width="30" height="20"/>'
                    '<image href="missing.png" width="10" height="8"/></svg>')
        res = self.call({"method": "invoke", "params": {
            "capability": "vector.render.raster@1", "settings": {},
            "inputs": {"vector": {"path": source}}, "output_dir": self.tmp}})[0]
        warnings = res["result"]["outputs"]["image"]["props"]["warnings"]
        self.assertIn("missing.png", warnings[0])

    def test_svg_in_an_unknown_encoding_is_refused(self):
        path = os.path.join(self.tmp, "encoded.svg")
        for declaration in ('<?xml version="1.0"?>', '<?xml version="1.0" encoding="unicode_escape"?>', '<?xml version="1.0" encoding="nonsense"?>'):
            with self.subTest(declaration=declaration):
                with open(path, "wb") as f:
                    f.write((declaration + '<svg xmlns="http://www.w3.org/2000/svg" width="9" height="9"><title>\u00e9</title></svg>').encode("latin-1"))
                res = self.call({"method": "invoke", "params": {"capability": "vector.render.raster@1", "settings": {},
                                                                "inputs": {"vector": {"path": path}}, "output_dir": self.tmp}})[0]
                self.assertIn("UTF-8", res["error"]["message"])

    def test_oversized_render_is_refused_with_a_message(self):
        svg = os.path.join(self.tmp, "big.svg")
        with open(svg, "w", encoding="utf-8") as f:
            f.write('<svg xmlns="http://www.w3.org/2000/svg" width="8192" height="8192"><rect width="1" height="1"/></svg>')
        res = self.call({"method": "invoke", "params": {
            "capability": "vector.render.raster@1", "settings": {"zoom": 16},
            "inputs": {"vector": {"path": svg}}, "output_dir": self.tmp,
        }})[0]
        self.assertIn("131072x131072", res["error"]["message"])

    def outline(self, font, capability="vector.text.to-path", **settings):
        """Convert an SVG with one word."""
        svg = os.path.join(self.tmp, "text.svg")
        with open(svg, "w", encoding="utf-8") as f:
            f.write(f'<svg xmlns="http://www.w3.org/2000/svg" width="200" height="60"><text y="40" font-size="30"{font}>Out</text></svg>')
        res = self.call({"method": "invoke", "params": {"capability": capability + "@1", "settings": settings,
                         "inputs": {"vector": {"path": svg, "format": "svg"}}, "output_dir": self.tmp}})[0]
        if "error" in res:
            return res["error"]["message"], None
        output = res["result"]["outputs"]["vector"]
        with open(output["path"], encoding="utf-8") as f:
            return f.read(), output["props"]

    def test_text_in_a_font_that_is_not_installed_is_kept(self):
        for capability in ("vector.text.to-path", "vector.svg.normalize"):
            for font in ("", ' font-family="sans-serif"', ' font-family="monospace"', ' font-family="fantasy"', ' font-family="No Such Font"',
                         ' font-family="No Such Font, serif"'):
                with self.subTest(capability=capability, font=font):
                    svg, props = self.outline(font, capability)
                    if props is None:       # a computer without any font
                        self.assertIn("no font is installed", svg)
                        continue
                    self.assertEqual(props["paths"], 1)
                    self.assertGreater(len(svg), 500)
                    warnings = props.get("warnings", [])
                    self.assertEqual(any("No Such Font" in warning for warning in warnings), "No Such" in font)
                    self.assertEqual(len(warnings), int("No Such" in font))

    def test_the_default_font_can_be_a_kind_of_font(self):
        for kind in ("sans-serif", "monospace", "serif"):
            by_default, props = self.outline("", default_font=kind)
            if props is not None:
                self.assertEqual(by_default, self.outline(f' font-family="{kind}"')[0])
        _, props = self.outline("", default_font="No Such Font")
        if props is not None:
            self.assertEqual((props["paths"], props["warnings"]), (1, ['Font not installed, another one is used: "No Such Font"']))

    def test_css_variables_have_their_values(self):
        box = '<rect width="9" height="9" {}/>'
        cases = {
            box.format('fill="var(--fill-0, #00aaff)"'): '"#00aaff"',
            box.format('fill="none" stroke="var( --s , rgb(1, 2, 3) )"'): 'stroke="#010203"',
            "<style>:root{--c:red}rect{fill:var(--c)}</style>" + box.format(""): '"#ff0000"',
            "<style>/* { */:root{--c:red}@media print{:root{--c:blue}}rect{fill:var(--c)}</style>" + box.format(""): '"#ff0000"',
            "<style>@charset 'x';svg{--c:var(--d)}:root{--d:teal}</style>" + box.format('style="/* don\'t */fill:var(--c)"'): '"#008080"',
            """<style>rect{font-family:'a\\'b';fill:red;stroke:var(--s, blue)}</style>""" + box.format(""): '"#ff0000"',
            '<g style="--c:red"><g style="--d:var(--c);--c:blue">' + box.format('fill="var(--d)"') + "</g></g>": '"#0000ff"',
            '<g style="--ink:red;--shade:var(--ink)">' + box.format('fill="var(--shade, blue)"') + "</g>": '"#ff0000"',
            box.format('style="--shade:var(--ink, lime);--ink:red;fill:var(--shade)"'): '"#ff0000"',
            '<g style="--c:red;--d:var(--c)">' + box.format('style="--c:blue;fill:var(--d)"') + "</g>": '"#ff0000"',
            '<g style="--c:red">' + box.format('style="--d:var(--c);fill:var(--d)"') + "</g>": '"#ff0000"',
            box.format('style="--a:var(--b);--b:var(--a, blue);fill:var(--a, lime)"'): '"#00ff00"',
            '<g style="--c:lime"><g style="--c:navy">' + box.format('style="fill:VAR(--c)"') + "</g></g>": '"#000080"',
            # Not sure or no value: as before
            "<style>rect{fill:blue}.b{fill:var(--missing)}</style>" + box.format('class="b"'): '"#000000"',
            "<style>:root{--c:blue}.a{--c:red}</style>" + box.format('class="a" fill="var(--c, lime)"'): '"#000000"',
            '<style>.a{fill:var(--c, blue)}</style><g style="--c:red">' + box.format('class="a"') + "</g>": '"#000000"',
            "<style>:root{--a:var(--b);--b:var(--a)}</style>" + box.format('fill="var(--a, red)"'): '"#ff0000"',
        }
        path = os.path.join(self.tmp, "variables.svg")
        for capability in ("vector.svg.normalize", "vector.text.to-path"):
            for artwork, expected in cases.items():
                with self.subTest(capability=capability, artwork=artwork):
                    with open(path, "w", encoding="utf-8") as f:
                        f.write(f'<svg xmlns="http://www.w3.org/2000/svg" width="20" height="20">{artwork}</svg>')
                    output = self.call({"method": "invoke", "params": {"capability": capability + "@1", "settings": {},
                                        "inputs": {"vector": {"path": path}}, "output_dir": self.tmp}})[0]["result"]["outputs"]["vector"]
                    with open(output["path"], encoding="utf-8") as f:
                        self.assertIn(expected, f.read())

    def test_css_variables_without_an_end(self):
        """Files made to keep the tool busy for hours."""
        grow = "".join(f"--a{i}:var(--a{i + 1})var(--a{i + 1});" for i in range(60)) + "--a60:red;"
        chain = "".join(f"--a{i}:var(--a{i + 1});" for i in range(2000)) + "--a2000:red;"
        path = os.path.join(self.tmp, "busy.svg")
        for style in (f":root{{{grow}}}", f":root{{{chain}}}", "/* " * 40000, "a " * 40000, "var(" * 40000, "var(--a," * 5000 + ")" * 5000):
            with open(path, "w", encoding="utf-8") as f:
                f.write(f'<svg xmlns="http://www.w3.org/2000/svg" width="9" height="9"><style>{style}</style>'
                        + '<rect width="9" height="9" fill="var(--a0)"/>' * 500 + "</svg>")
            start = time.monotonic()
            res = self.call({"method": "invoke", "params": {"capability": "vector.svg.normalize@1", "settings": {},
                             "inputs": {"vector": {"path": path}}, "output_dir": self.tmp}})[0]
            self.assertIn("result", res)
            self.assertLess(time.monotonic() - start, 20)
        self.assertEqual(sorted(os.listdir(self.tmp)), ["busy.svg", "normalized.svg"])

    def test_css_variables_in_a_picture_and_a_linked_image(self):
        """The picture is the same as without variables, and the image is still found."""
        shutil.copyfile(os.path.join(ROOT, "conformance", "fixtures", "image", "landscape.png"), os.path.join(self.tmp, "photo.png"))
        os.mkdir(os.path.join(self.tmp, "out"))
        pictures = []
        for name, paint in (("plain", "red"), ("variable", "var(--c, red)")):
            path = os.path.join(self.tmp, name + ".svg")
            with open(path, "w", encoding="utf-8") as f:
                f.write('<svg xmlns="http://www.w3.org/2000/svg" width="40" height="40"><image href="photo.png" width="20" height="20"/>'
                        f'<image href="gone.png" width="9" height="9"/><circle cx="30" cy="30" r="9" fill="{paint}"/></svg>')
            image = self.call({"method": "invoke", "params": {"capability": "vector.render.raster@1", "settings": {},
                               "inputs": {"vector": {"path": path}}, "output_dir": os.path.join(self.tmp, "out")}})[0]["result"]["outputs"]["image"]
            self.assertEqual(image["props"]["warnings"], ["Missing linked SVG image: 'gone.png'"])
            with open(image["path"], "rb") as f:
                pictures.append(f.read())
        self.assertEqual(pictures[0], pictures[1])

    def labels(self, content, capability="vector.svg.normalize", size='width="400" height="200"', **settings):
        """The output for an SVG with HTML in it. H stands for the namespace of HTML."""
        path = os.path.join(self.tmp, "labels.svg")
        with open(path, "w", encoding="utf-8") as f:
            f.write(f'<svg xmlns="http://www.w3.org/2000/svg" {size}>{content}</svg>'.replace(" H", ' xmlns="http://www.w3.org/1999/xhtml"'))
        reply = self.call({"method": "invoke", "params": {"capability": capability, "settings": settings, "output_dir": self.tmp,
                                                         "inputs": {"vector": {"path": path, "format": "svg"}}}})[0]
        return next(iter(reply["result"]["outputs"].values()))

    def boxes(self, out):
        """For each text in a normalized SVG: its colour, and its left, top, right and bottom."""
        found = []
        for group in ET.parse(out["path"]).getroot().iter(f"{SPACE}g"):
            if group.find(f"{SPACE}path") is None or group.find(f"{SPACE}g") is not None:
                continue
            paths = group.findall(f"{SPACE}path")
            numbers = [float(n) for path in paths for n in re.findall(r"-?[\d.]+", path.get("d"))]
            found.append((paths[0].get("fill"), min(numbers[::2]), min(numbers[1::2]), max(numbers[::2]), max(numbers[1::2])))
        return found

    def test_labels_of_a_mermaid_diagram_are_drawn(self):
        # as Mermaid writes them: the colour comes from a rule, the place from the groups around
        out = self.labels("""<style>#m{font-family:sans-serif;font-size:16px;fill:#333} #m .nodeLabel{color:#131300}
            #m .label text,#m .other{fill:red;color:red} #m .edgeLabel{background-color:rgba(232,232,232,0.8)}</style>
            <g id="m"><g class="label" transform="translate(50 60)"><foreignObject width="110" height="24">
            <div H style="display: table-cell; white-space: nowrap; line-height: 1.5; text-align: center;"><span class="nodeLabel"><p>Upload photo</p></span></div>
            </foreignObject></g><g transform="translate(5 5)"><foreignObject width="30" height="24">
            <div H class="edgeLabel">Yes</div></foreignObject></g></g>""")
        self.assertNotIn("warnings", out["props"])
        (color, left, top, right, bottom), _ = self.boxes(out)
        self.assertEqual(color, "#131300")
        self.assertAlmostEqual((left + right) / 2, 55, delta=2)        # the middle of the label, in its own group
        self.assertTrue(4 <= top < bottom <= 24, (top, bottom))
        with open(out["path"], encoding="utf-8") as f:
            self.assertIn('fill="#e8e8e8"', f.read())                  # the paper of the label on the line

    def test_labels_show_in_a_picture(self):
        label = '<foreignObject width="100" height="40"><p H style="font-size:30px;color:#ff0000">{}</p></foreignObject>'
        shown = []
        for words in ("Hello", ""):
            with open(self.labels(label.format(words), "vector.render.raster")["path"], "rb") as f:
                shown.append(f.read())
        self.assertNotEqual(*shown)

    def test_long_labels_are_broken_to_their_width(self):
        words = "A long label that has to be broken over several lines"
        label = '<foreignObject x="20" width="150" height="90"><div H style="{}">' + words + "</div></foreignObject>"
        lines = self.boxes(self.labels(label.format("text-align:right")))
        self.assertGreater(len(lines), 2)
        for _, left, _, right, _ in lines:
            self.assertGreater(left, 15)
            self.assertAlmostEqual(right, 170, delta=3)
        self.assertEqual([a[4] < b[4] for a, b in zip(lines, lines[1:])], [True] * (len(lines) - 1))
        self.assertEqual(len(self.boxes(self.labels(label.format("white-space:nowrap")))), 1)

    def test_rules_for_svg_text_do_not_move_a_label(self):
        label = """<style>{}</style><g class="label"><foreignObject x="120" width="150" height="24">
                   <div H style="font-size:16px;text-align:{}">Workshop</div></foreignObject></g>"""
        for align in ("left", "center", "right"):
            as_written = self.boxes(self.labels(label.format("", align)))
            for rule in ("text-anchor:start", "text-anchor:middle", "text-anchor:end", "dominant-baseline:central"):
                with self.subTest(align=align, rule=rule):
                    self.assertEqual(self.boxes(self.labels(label.format(f".label text {{ {rule} }}", align))), as_written)

    def test_rules_for_svg_text_do_not_change_the_letters_of_a_label(self):
        label = """<style>{}</style><g class="label"><foreignObject x="20" width="250" height="24">
                   <div H style="font-size:16px;{}">Work<b>shop</b></div></foreignObject></g>"""
        for own in ("", "font-family:monospace;letter-spacing:2px"):
            as_written = self.boxes(self.labels(label.format("", own)))
            for rule in ("font-weight:bold", "font-style:italic", "font-family:monospace", "font-family:sans-serif", "font-size:30px",
                         "font-variant:small-caps", "letter-spacing:5px", "word-spacing:9px", "text-decoration:underline"):
                for target in ("text", "tspan"):
                    with self.subTest(own=own, rule=rule, target=target):
                        self.assertEqual(self.boxes(self.labels(label.format(f".label {target} {{ {rule} }}", own))), as_written)
        # what the parts around the label pass on still counts, as in a browser
        wide = self.boxes(self.labels(label.format(".label { letter-spacing:5px }", "")))
        self.assertGreater(wide[0][3], self.boxes(self.labels(label.format("", "")))[0][3] + 30)

    def test_spaces_that_a_label_keeps(self):
        def widths(words, style, room=300):
            label = f'<foreignObject width="{room}" height="90"><div H style="white-space:{style}">{words}</div></foreignObject>'
            return [right - left for _, left, _, right, _ in self.boxes(self.labels(label))]

        close, far = widths("a b", "normal"), widths("a b", "pre")
        self.assertEqual(close, far)
        self.assertEqual(widths("a    b", "normal"), close)
        for style in ("pre-wrap", "break-spaces"):
            with self.subTest(style):
                self.assertEqual(widths("a b", style), close)
                self.assertEqual(widths("a    b", style), widths("a    b", "pre"))
                self.assertGreater(widths("a    b", style)[0], close[0] + 8)
                # a line that is broken at the spaces starts with its word
                self.assertEqual(widths("word    word", style, 50), widths("word", style) * 2)
                self.assertEqual(widths("a  <b>b</b>", style), widths("a  <b>b</b>", "pre"))

    def test_lines_styles_and_places_of_labels(self):
        out = self.labels("""<foreignObject width="200" height="100"><div H style="display:flex;align-items:center;justify-content:center">
            <span>one <b>two</b></span></div></foreignObject>""")
        (_, left, top, right, bottom), = self.boxes(out)
        self.assertAlmostEqual((left + right) / 2, 100, delta=2)
        self.assertAlmostEqual((top + bottom) / 2, 50, delta=4)
        rows = self.boxes(self.labels("""<foreignObject width="50%" height="100"><div H>First<br/><br/>Third<ul><li>a</li></ul></div>
            <p H style="display:none">gone</p></foreignObject>"""))
        self.assertEqual(len(rows), 3)
        self.assertAlmostEqual(rows[1][4] - rows[0][4], 2 * 1.2 * 16, delta=1)      # the empty line between keeps its height
        # paragraphs have space around them, which most diagram programs turn off. Where two meet, one counts
        label = '<foreignObject width="99" height="99"><div H><p{0}>I</p><p{0}>I</p></div></foreignObject>'
        apart, close = (self.boxes(self.labels(label.format(style))) for style in ("", " style='margin:0'"))
        for number in (0, 1):
            self.assertAlmostEqual(apart[number][4] - close[number][4], 16 * (number + 1), delta=0.5)
        # unless the label is too low for them: then the page it comes from had none
        low = self.boxes(self.labels(label.format("").replace('height="99"', 'height="40"')))
        self.assertEqual([box[4] for box in low], [box[4] for box in close])

    def test_labels_with_more_than_words(self):
        out = self.labels('<foreignObject width="100" height="40"><div H><img src="a.png"/>Cat</div></foreignObject>')
        self.assertIn("<img>", out["props"]["warnings"][0])
        self.assertEqual(len(self.boxes(out)), 1)
        # draw.io adds plain text for programs without HTML. Both would be one on the other.
        out = self.labels("""<switch><foreignObject width="100" height="40"><p H>A much longer label</p></foreignObject>
            <text y="20">I</text></switch>""")
        (_, left, _, right, _), = self.boxes(out)
        self.assertLess(right - left, 10)

    def test_an_svg_cannot_pull_in_pictures_from_outside_its_folder(self):
        secret = os.path.join(self.tmp, "private", "photo.png")
        folder = os.path.join(self.tmp, "work")
        os.makedirs(os.path.dirname(secret))
        os.makedirs(folder)
        shutil.copyfile(os.path.join(ROOT, "conformance", "fixtures", "image", "landscape.png"), secret)
        path = secret.replace("\\", "/")
        xlink = 'xmlns:xlink="http://www.w3.org/1999/xlink"'

        def svg(content, doctype=""):
            return (f'{doctype}<svg xmlns="http://www.w3.org/2000/svg" {xlink} width="40" height="40">'
                    f'{content}</svg>').encode("utf-8")

        plain = svg('<rect width="40" height="40" fill="#00aa00"/>')
        image = '<rect width="40" height="40" fill="#00aa00"/><image {}="{}" width="40" height="40"/>'
        absolute = svg(image.format("href", path))
        nested = "data:image/svg+xml;base64," + base64.b64encode(absolute).decode()
        cases = {
            "absolute": absolute,
            "xlink": svg(image.format("xlink:href", path)),
            "parent folder": svg(image.format("href", "../private/photo.png")),
            "inner parent folder": svg(image.format("href", "a/../../private/photo.png")),
            "escaped letters": svg(image.format("href", path.replace("p", "&#112;"))),
            "entity": svg(image.format("href", "&where;"), f'<!DOCTYPE svg [<!ENTITY where "{path}">]>'),
            "compressed": gzip.compress(absolute),
            "filter": svg('<rect width="40" height="40" fill="#00aa00"/><filter id="f"><feImage '
                          f'href="{path}"/></filter><rect width="40" height="40" filter="url(#f)"/>'),
            "network share": svg(image.format("href", "\\\\server\\share\\photo.png")),
        }
        names = list(cases)

        def requests(files, tag):
            for number, data in enumerate(files):
                source, out = os.path.join(folder, f"{tag}{number}.svg"), os.path.join(self.tmp, f"{tag}{number}")
                os.makedirs(out)
                with open(source, "wb") as f:
                    f.write(data)
                for capability in ("vector.render.raster@1", "vector.svg.normalize@1", "vector.text.to-path@1"):
                    yield {"method": "invoke", "params": {"capability": capability, "settings": {},
                                                          "inputs": {"vector": {"path": source}}, "output_dir": out}}

        def content(reply):
            (output,) = reply["result"]["outputs"].values()
            with open(output["path"], "rb") as f:
                return output["props"].get("warnings", []), f.read()

        (_, picture), (_, drawing), (_, outlined) = map(content, self.call(*requests([plain], "plain")))
        replies = self.call(*requests(cases.values(), "case"))
        for number, name in enumerate(names):
            for reply, clean in zip(replies[number * 3:number * 3 + 3], (picture, drawing, outlined)):
                with self.subTest(case=name):
                    warnings, data = content(reply)
                    self.assertNotIn(b"data:image", data)
                    if name != "filter":
                        self.assertEqual(data, clean)
                    self.assertTrue(any("outside" in warning for warning in warnings), warnings)

        # A drawing inside the file is not a way around it either.
        for reply in self.call(*requests([svg(image.format("href", nested))], "nested")):
            data = content(reply)[1]
            self.assertNotIn(b"image/png", data)
            if data.startswith(b"\x89PNG"):
                self.assertEqual(data, picture)

    def test_pictures_in_the_svg_folder_or_file_are_kept(self):
        fixture = os.path.join(ROOT, "conformance", "fixtures", "image", "landscape.png")
        shutil.copyfile(fixture, os.path.join(self.tmp, "photo.png"))
        with open(fixture, "rb") as f:
            inline = "data:image/png;base64," + base64.b64encode(f.read()).decode()
        for link in ("photo.png", "./photo.png", inline):
            source = os.path.join(self.tmp, "kept.svg")
            with open(source, "w", encoding="utf-8") as f:
                f.write(f'<svg xmlns="http://www.w3.org/2000/svg" width="40" height="40"><image href="{link}" width="40" height="40"/></svg>')
            with self.subTest(link=link[:20]):
                output = self.call({"method": "invoke", "params": {
                    "capability": "vector.svg.normalize@1", "settings": {},
                    "inputs": {"vector": {"path": source}}, "output_dir": self.tmp}})[0]["result"]["outputs"]["vector"]
                with open(output["path"], encoding="utf-8") as f:
                    self.assertIn("data:image/png", f.read())
                self.assertNotIn("warnings", output["props"])

    def test_photos_look_as_in_a_browser(self):
        def saved(image, kind, **options):
            data = io.BytesIO()
            image.save(data, kind, **options)
            return data.getvalue()

        halves = Image.new("RGB", (32, 16), "blue")
        halves.paste("red", (0, 0, 16, 16))
        turned = Image.Exif()
        turned[0x0112] = 6                  # a phone photo: turn it to the right to look at it
        source = os.path.join(self.tmp, "card.svg")
        for name, data, size in (("print.jpg", saved(halves.convert("CMYK"), "JPEG", quality=95), (32, 16)),
                                 ("phone.jpg", saved(halves, "JPEG", quality=95, exif=turned), (16, 32)),
                                 ("both.jpg", saved(halves.convert("CMYK"), "JPEG", quality=95, exif=turned), (16, 32)),
                                 ("phone.webp", saved(halves, "WEBP", lossless=True, exif=turned), (16, 32))):
            with open(os.path.join(self.tmp, name), "wb") as f:
                f.write(data)
            embedded = f"data:image/{name[-4:].strip('.').replace('jpg', 'jpeg')};base64,{base64.b64encode(data).decode()}"
            for link in (name, embedded):
                with self.subTest(name=name, link=link[:20]):
                    with open(source, "w", encoding="utf-8") as f:
                        f.write(f'<svg xmlns="http://www.w3.org/2000/svg" width="{size[0]}" height="{size[1]}"><image href="{link}"/></svg>')
                    output = self.call({"method": "invoke", "params": {
                        "capability": "vector.render.raster@1", "settings": {},
                        "inputs": {"vector": {"path": source}}, "output_dir": self.tmp}})[0]["result"]["outputs"]["image"]
                    with Image.open(output["path"]) as shown:
                        for spot, colour in (((2, 2), "red"), ((size[0] - 3, size[1] - 3), "blue")):
                            distance = max(abs(a - b) for a, b in zip(shown.getpixel(spot), ImageColor.getcolor(colour, "RGBA")))
                            self.assertLess(distance, 6, colour)

    def test_an_unreadable_svg_is_refused(self):
        source = os.path.join(self.tmp, "broken.svg")
        with open(source, "w", encoding="utf-8") as f:
            f.write('<svg xmlns="http://www.w3.org/2000/svg" width="4" height="4"><image href="/a.png"></svg>')
        for capability in ("vector.render.raster@1", "vector.svg.normalize@1", "vector.text.to-path@1"):
            reply = self.call({"method": "invoke", "params": {
                "capability": capability, "settings": {}, "inputs": {"vector": {"path": source}}, "output_dir": self.tmp}})[0]
            self.assertIn("could not be read", reply["error"]["message"])

    def test_render_reports_unavailable_relative_images_in_the_reply(self):
        present = os.path.join(self.tmp, "ok image.png")
        shutil.copyfile(os.path.join(ROOT, "conformance", "fixtures", "image", "landscape.png"), present)
        svg = os.path.join(self.tmp, "card.svg")
        with open(svg, "w", encoding="utf-8") as f:
            f.write(
                '<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="10" height="10">'
                '<image href="ok%20image.png?v=2" width="1" height="1"/>'
                '<image href="missing.png" width="1" height="1"/>'
                '<image href="missing.png" width="1" height="1"/>'
                '<filter id="filter"><feImage xlink:href="also_missing.png"/></filter>'
                '<image href="https://example.com/a.png"/>'
                '<image href="//example.com/a.png"/>'
                '<image href="data:image/png;base64,AA=="/>'
                '<image href="#fragment"/>'
                '<image href="%2e%2e/outside.png"/>'
                '</svg>'
            )
        result = self.call({"method": "invoke", "params": {
            "capability": "vector.render.raster@1", "settings": {},
            "inputs": {"vector": {"path": svg}}, "output_dir": self.tmp,
        }})[0]["result"]["outputs"]["image"]
        self.assertTrue(os.path.isfile(result["path"]))
        self.assertEqual(result["props"]["warnings"], [
            "Missing linked SVG image: 'missing.png'",
            "Missing linked SVG image: 'also_missing.png'",
        ])


if __name__ == "__main__":
    unittest.main()
