"""Provider tests for resvg adapter."""
import base64
import gzip
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest

from PIL import Image, ImageColor

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
ADAPTER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "adapter.py")
SVG = os.path.join(ROOT, "conformance", "fixtures", "vector", "mark.svg")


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


class LottieTests(unittest.TestCase):
    """The numbers here are what a Lottie player reads. How it looks was compared with resvg's own drawing."""

    setUp, tearDown, call = ResvgTests.setUp, ResvgTests.tearDown, ResvgTests.call

    def convert(self, body, size=(100, 50), **settings):
        path = os.path.join(self.tmp, "in.svg")
        with open(path, "w", encoding="utf-8") as f:
            f.write(f'<svg xmlns="http://www.w3.org/2000/svg" width="{size[0]}" height="{size[1]}">{body}</svg>')
        reply = self.call({"method": "invoke", "params": {
            "capability": "vector.convert.to-lottie@1", "settings": {"seconds": 3, "fps": 30, **settings},
            "inputs": {"vector": {"path": path, "format": "svg"}}, "output_dir": self.tmp}})[0]
        if "error" in reply:
            return None, reply["error"]["message"]
        output = reply["result"]["outputs"]["animation"]
        with open(output["path"], encoding="utf-8") as f:
            return json.load(f), output["props"]

    def shapes(self, body, **more):
        lottie, _ = self.convert(body, **more)
        (layer,) = lottie["layers"]
        return [{item["ty"]: item for item in group["it"]} for group in layer["shapes"]]

    def test_size_and_time(self):
        lottie, props = self.convert('<rect width="10" height="10"/>', seconds=2, fps=60)
        self.assertEqual([lottie[key] for key in ("w", "h", "fr", "ip", "op")], [100, 50, 60, 0, 120])
        self.assertEqual(props, {"width": 100, "height": 50, "fps": 60, "duration_sec": 2.0})
        self.assertEqual(sorted(name for name in os.listdir(self.tmp)), ["animation.json", "in.svg"])

    def test_the_top_shape_comes_first_and_outlines_lie_on_fills(self):
        top, outline, fill = self.shapes('<path id="low" fill="#f00" stroke="#0f0" stroke-width="3" d="M0 0H10V10Z"/><rect width="5" height="5" fill="#00f"/>')
        self.assertEqual(top["fl"]["c"]["k"], [0, 0, 1])
        self.assertEqual((outline["st"]["c"]["k"], outline["st"]["w"]["k"]), ([0, 1, 0], 3))
        self.assertEqual(fill["fl"]["c"]["k"], [1, 0, 0])

    def test_transforms_go_into_the_points_and_the_line_width(self):
        (shape,) = self.shapes('<g transform="translate(10 5) scale(2)"><path fill="none" stroke="#000" stroke-width="2" d="M0 0L10 0L10 10Z"/></g>')
        self.assertEqual(shape["sh"]["ks"]["k"]["v"], [[10, 5], [30, 5], [30, 25]])
        self.assertTrue(shape["sh"]["ks"]["k"]["c"])
        self.assertEqual(shape["st"]["w"]["k"], 4)

    def test_an_uneven_transform_also_stretches_the_line(self):
        (shape,) = self.shapes('<path transform="scale(3 1)" fill="none" stroke="#000" d="M0 0L10 0"/>')
        self.assertEqual((shape["st"]["w"]["k"], shape["tr"]["s"]["k"]), (1, [300, 100]))

    def test_a_quadratic_curve_keeps_its_form(self):
        (shape,) = self.shapes('<path d="M0 0Q15 30 30 0"/>')
        curve = shape["sh"]["ks"]["k"]
        self.assertEqual((curve["o"][0], curve["i"][1]), ([10, 20], [-10, 20]))

    def test_gradients(self):
        stops = '<stop offset="0" stop-color="#f00"/><stop offset="1" stop-color="#00f" stop-opacity=".5"/>'
        (line,) = self.shapes(f'<linearGradient id="a">{stops}</linearGradient><rect x="10" width="40" height="40" fill="url(#a)"/>')
        ramp = line["gf"]
        self.assertEqual((ramp["t"], ramp["s"]["k"], ramp["e"]["k"]), (1, [10, 0], [50, 0]))
        self.assertEqual((ramp["g"]["p"], ramp["g"]["k"]["k"]), (2, [0, 1, 0, 0, 1, 0, 0, 1, 0, 1, 1, 0.5]))
        # An oval gradient is a round one, stretched with its shape.
        (oval,) = self.shapes(f'<radialGradient id="a">{stops}</radialGradient><rect width="80" height="40" fill="url(#a)"/>')
        across, down = oval["tr"]["s"]["k"]
        self.assertAlmostEqual(across / down, 2, places=3)
        self.assertEqual(oval["gf"]["t"], 2)

    def test_opacity_counts_for_a_whole_group_and_not_for_what_follows(self):
        lottie, _ = self.convert('<g opacity=".5"><rect width="20" height="20"/><rect x="10" width="20" height="20"/></g><rect width="5" height="5"/>')
        after, group = lottie["layers"]
        self.assertEqual((after["ks"]["o"]["k"], len(after["shapes"])), (100, 1))
        self.assertEqual((group["ks"]["o"]["k"], len(group["shapes"])), (50, 2))

    def test_clips_and_masks(self):
        square = '<rect width="40" height="40" fill="#f00" {}/>'
        lottie, _ = self.convert('<clipPath id="c"><circle cx="20" cy="20" r="10"/></clipPath>' + square.format('clip-path="url(#c)"'))
        window, content = lottie["layers"]
        self.assertEqual((window["td"], content["tt"]), (1, 1))
        lottie, _ = self.convert('<mask id="m"><circle cx="20" cy="20" r="10" fill="#fff"/></mask>' + square.format('mask="url(#m)"'))
        self.assertEqual(lottie["layers"][1]["tt"], 3)
        # A clip to the canvas, as design tools write it, changes nothing.
        lottie, _ = self.convert('<clipPath id="c"><rect width="100" height="50"/></clipPath>' + square.format('clip-path="url(#c)"'))
        self.assertEqual((len(lottie["layers"]), lottie["assets"]), (1, []))

    def test_a_clip_one_pixel_inside_the_canvas_counts(self):
        drawing = '<clipPath id="c"><rect x="{}" y="{}" width="{}" height="{}"/></clipPath><rect width="30" height="30" fill="#f00" clip-path="url(#c)"/>'
        for size, clip, layers in (((24, 24), (0, 0, 24, 24), 1), ((24, 24), (0, 0, 23, 24), 2), ((24, 24), (0, 0, 24, 23), 2),
                                   ((24, 24), (1, 0, 23, 24), 2), ((24, 24), (0, 1, 24, 23), 2), ((24, 24), (0, 0, 23.5, 24), 2),
                                   ((24.5, 24.5), (0, 0, 24.5, 24.5), 1)):          # Lottie rounds such a canvas up to 25
            with self.subTest(size=size, clip=clip):
                self.assertEqual(len(self.convert(drawing.format(*clip), size=size)[0]["layers"]), layers)

    def test_a_clip_with_the_corners_of_the_canvas_is_not_always_the_canvas(self):
        drawing = '<clipPath id="c"><path d="{}"/></clipPath><rect width="30" height="30" fill="#f00" clip-path="url(#c)"/>'
        for path, layers in (("M0 0L24 0L24 24L0 24Z", 1), ("M0 24L24 24L24 0L0 0Z", 1), ("M0 0L24 24L24 0L0 24Z", 2),
                             ("M0 0L24 24L0 24L24 0Z", 2), ("M0 0L24 0L24 24L24 0Z", 2)):
            with self.subTest(path):
                self.assertEqual(len(self.convert(drawing.format(path), size=(24, 24))[0]["layers"]), layers)

    def test_what_is_left_out_is_named(self):
        for word, body in {
            "filter": '<filter id="f"><feGaussianBlur stdDeviation="2"/></filter><rect width="9" height="9" filter="url(#f)"/>',
            "pattern": '<pattern id="p" width="4" height="4" patternUnits="userSpaceOnUse"><rect width="2" height="2"/></pattern>'
                       '<rect width="9" height="9" fill="url(#p)"/><rect width="2" height="2"/>',
            "plus-lighter": '<rect width="9" height="9" style="mix-blend-mode:plus-lighter"/>',
            "inner circle": '<radialGradient id="g" fr=".2"><stop/><stop offset="1" stop-color="#fff"/></radialGradient>'
                            '<rect width="9" height="9" fill="url(#g)"/>',
            "motion": '<rect width="9" height="9"><animate attributeName="x" to="50" dur="1s"/></rect>',
        }.items():
            with self.subTest(word):
                self.assertIn(word, " ".join(self.convert(body)[1]["warnings"]))

    def test_an_empty_drawing_is_refused(self):
        self.assertIn("nothing in this SVG", self.convert("<g/>")[1])


if __name__ == "__main__":
    unittest.main()
