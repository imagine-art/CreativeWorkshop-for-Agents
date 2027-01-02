"""Tests for animation.generate.draw-on. They play the animation themselves and compare what it shows with the drawing."""
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest

import resvg_py
from PIL import Image, ImageChops, ImageStat

ADAPTER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "adapter.py")
PIXEL = ("data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==")


def at(value, frame):
    """The value of a Lottie property at a frame. Easing is left out, so ask only for moments before or after a change."""
    if not value["a"]:
        return value["k"]
    shown = value["k"][0]["s"]
    for key in value["k"]:
        if key["t"] <= frame:
            shown = key["s"]
    return shown[0]


def trimmed(items, frame):
    return next((at(item["e"], frame) for item in items if item["ty"] == "tm"), 100)


class Player:
    """Draws one frame with resvg. A line that is only partly there is left out."""

    def __init__(self, lottie, frame):
        self.lottie, self.frame, self.defs = lottie, frame, []
        self.scenes = {asset["id"]: asset for asset in lottie["assets"]}

    def picture(self):
        body = self.layers(self.lottie["layers"])
        return render(f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.lottie["w"]}" height="{self.lottie["h"]}">'
                      f'<defs>{"".join(self.defs)}</defs>{body}</svg>')

    def layers(self, layers):
        shown, n = [], 0
        while n < len(layers):
            layer = layers[n]
            if layer.get("td"):
                cutter = self.layer(layer)      # it may need other definitions first
                self.defs.append(f'<mask id="m{len(self.defs)}" style="mask-type:{"alpha" if layers[n + 1]["tt"] == 1 else "luminance"}" maskUnits='
                                 f'"userSpaceOnUse" width="9999" height="9999">{cutter}</mask>')
                shown.append(f'<g mask="url(#m{len(self.defs) - 1})">{self.layer(layers[n + 1])}</g>')
                n += 1
            else:
                shown.append(self.layer(layer))
            n += 1
        return "".join(reversed(shown))

    def layer(self, layer):
        inside = {0: lambda: self.layers(self.scenes[layer["refId"]]["layers"]), 2: lambda: self.image(layer),
                  4: lambda: self.shapes(layer["shapes"])}[layer["ty"]]()
        return f'<g opacity="{at(layer["ks"]["o"], self.frame) / 100}">{inside}</g>'

    def image(self, layer):
        asset, place = self.scenes[layer["refId"]], layer["ks"]["p"]["k"]
        return f'<image x="{place[0]}" y="{place[1]}" width="{asset["w"]}" height="{asset["h"]}" href="{asset["p"]}"/>'

    def shapes(self, groups):
        return "".join(self.group(group["it"]) for group in reversed(groups))

    def group(self, items):
        place, paint = items[-1], items[-2]
        if trimmed(items, self.frame) < 100 or not at(place["o"], self.frame):
            return ""
        d = "".join(self.path(item["ks"]["k"]) for item in items if item["ty"] == "sh")
        if paint["ty"] in ("gf", "gs"):
            color = f"url(#m{len(self.defs)})"
            self.defs.append(self.gradient(paint))
        else:
            color = "#" + "".join(f"{round(c * 255):02x}" for c in paint["c"]["k"][:3])
        look = {"fill": color, "fill-rule": "evenodd" if paint.get("r") == 2 else "nonzero", "fill-opacity": paint["o"]["k"] / 100}
        if paint["ty"] in ("st", "gs"):
            look = {"fill": "none", "stroke": color, "stroke-width": paint["w"]["k"], "stroke-opacity": paint["o"]["k"] / 100,
                    "stroke-linecap": ("butt", "round", "square")[paint["lc"] - 1], "stroke-linejoin": ("miter", "round", "bevel")[paint["lj"] - 1],
                    "stroke-dasharray": " ".join(str(dash["v"]["k"]) for dash in paint.get("d", []) if dash["n"] != "o") or "none"}
        x, y = (side / 100 for side in place["s"]["k"])
        return (f'<path opacity="{at(place["o"], self.frame) / 100}" transform="rotate({place["r"]["k"]}) scale({x} {y})" d="{d}" '
                + " ".join(f'{name}="{value}"' for name, value in look.items()) + "/>")

    @staticmethod
    def path(k):
        points = list(zip(k["v"], k["i"], k["o"]))
        d = f'M{k["v"][0][0]} {k["v"][0][1]}'
        for (v, _, o), (w, i, _) in zip(points, points[1:] + points[:1] if k["c"] else points[1:]):
            d += f"C{v[0] + o[0]} {v[1] + o[1]} {w[0] + i[0]} {w[1] + i[1]} {w[0]} {w[1]}"
        return d + ("Z" if k["c"] else "")

    def gradient(self, paint):
        (x1, y1), (x2, y2), count, k = paint["s"]["k"], paint["e"]["k"], paint["g"]["p"], paint["g"]["k"]["k"]
        alpha = k[4 * count + 1::2] or [1] * count
        stops = "".join(f'<stop offset="{k[4 * n]}" stop-opacity="{alpha[n]}" stop-color="rgb({",".join(str(round(c * 255)) for c in k[4 * n + 1:4 * n + 4])})"/>'
                        for n in range(count))
        name = f'id="m{len(self.defs)}" gradientUnits="userSpaceOnUse"'
        if paint["t"] == 1:
            return f'<linearGradient {name} x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}">{stops}</linearGradient>'
        return f'<radialGradient {name} cx="{x1}" cy="{y1}" r="{((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5}">{stops}</radialGradient>'


def render(svg, **size):
    return Image.open(io.BytesIO(resvg_py.svg_to_bytes(svg_string=svg, background="#ffffff", **size))).convert("RGB")


class DrawOnTests(unittest.TestCase):
    def draw(self, body, head='width="300" height="200"', **settings):
        """The animation, or the error."""
        self.svg = f'<svg xmlns="http://www.w3.org/2000/svg" {head}>{body}</svg>'
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "drawing.svg")
            with open(path, "w", encoding="utf-8") as f:
                f.write(self.svg)
            request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
                "capability": "animation.generate.draw-on@1", "settings": {"size": 600, **settings}, "inputs": {"vector": {"path": path}}, "output_dir": tmp}}
            done = subprocess.run([sys.executable, "-I", "-X", "utf8", ADAPTER], input=json.dumps(request) + "\n",
                                  capture_output=True, text=True, encoding="utf-8", check=True)
            reply = json.loads(done.stdout.splitlines()[0])
            if "error" in reply:
                return reply["error"]["message"]
            made = reply["result"]["outputs"]["animation"]
            self.props = made["props"]
            with open(made["path"], encoding="utf-8") as f:
                return json.load(f)

    def assertEndsOn(self, lottie, svg=None):
        # Video at 30 frames a second shows every second frame, so the one before the last has to be finished too.
        for frame in (lottie["op"] - 2, lottie["op"] - 1):
            shown = Player(lottie, frame).picture()
            difference = ImageChops.difference(shown, render(svg or self.svg, width=shown.width, height=shown.height))
            self.assertLess(max(ImageStat.Stat(difference).mean), 1)
            self.assertLess(sum(difference.convert("L").histogram()[60:]) / shown.width / shown.height, 0.003)

    def pens(self, lottie):
        """(start, end) of every line that is drawn, in order."""
        found = []

        def look(layers):
            for layer in layers:
                for group in layer.get("shapes", []):
                    found.extend((item["e"]["k"][0]["t"], item["e"]["k"][1]["t"]) for item in group["it"] if item["ty"] == "tm")
        look(lottie["layers"])
        for asset in lottie["assets"]:
            look(asset.get("layers", []))
        return sorted(found)

    def test_it_ends_on_the_drawing(self):
        ramp = '<stop stop-color="#ff0"/><stop offset=".5" stop-color="#f0f" stop-opacity=".4"/><stop offset="1" stop-color="#008"/>'
        slant = 'gradientTransform="rotate(30 .5 .5) skewX(25) scale(.9 .6)"'
        for name, body in {
            "lines": '<path d="M20 130C60 20 90 20 80 110S50 190 60 140" fill="none" stroke="#123" stroke-width="5" stroke-linecap="round"/>'
                     '<path d="M150 20Q200 180 280 30" fill="none" stroke="red" stroke-width="4" stroke-dasharray="12 6 3"/>',
            "holes": '<path fill-rule="evenodd" d="M150 10L210 190L50 75H250L90 190z" fill="#c60"/><path d="M10 10h60v60h-60zM25 25v30h30v-30z" fill="#063"/>',
            "outline behind": '<path paint-order="stroke" d="M100 50h90v90h-90z" fill="#fc0" stroke="#000" stroke-width="16"/>',
            "slanted gradients": f'<defs><radialGradient id="r" {slant}>{ramp}</radialGradient><linearGradient id="l" {slant}>{ramp}</linearGradient></defs>'
                                 '<rect x="10" y="10" width="130" height="180" fill="url(#r)"/><rect x="155" y="10" width="130" height="180" fill="url(#l)"/>',
            "see-through": '<g opacity=".5"><rect x="20" y="20" width="120" height="120" fill="red" stroke="#000" stroke-width="20"/><circle cx="150" '
                           'cy="120" r="60" fill="blue"/></g><path d="M200 20L280 180M280 20L200 180" stroke="green" stroke-width="25" stroke-opacity=".4"/>',
            "clip and mask": '<defs><clipPath id="c"><path clip-rule="evenodd" d="M20 20H280V180H20zM60 60H120V140H60z"/></clipPath><mask id="m">'
                             '<rect width="160" height="200" fill="#fff"/><rect x="160" width="90" height="200" fill="#777"/></mask></defs>'
                             '<g clip-path="url(#c)"><rect width="300" height="200" fill="#06c" mask="url(#m)"/></g>',
            "no line can draw it": '<defs><filter id="f"><feDropShadow dx="4" dy="4" stdDeviation="3"/></filter><pattern id="p" width="10" height="10" '
                                   'patternUnits="userSpaceOnUse"><rect width="5" height="10" fill="red"/></pattern></defs><rect x="20" y="20" width="80" '
                                   'height="60" fill="#0a0" filter="url(#f)"/><rect x="150" y="20" width="80" height="60" fill="url(#p)"/>'
                                   f'<image x="20" y="120" width="40" height="40" href="{PIXEL}"/>',
            "uneven": '<g transform="scale(3 1)"><circle cx="40" cy="100" r="25" fill="none" stroke="#c00" stroke-width="6"/></g>',
        }.items():
            with self.subTest(name):
                lottie = self.draw(body, hold=0)
                self.assertEndsOn(lottie)
                blank = Player(lottie, 0).picture()
                self.assertEqual(blank.getextrema(), ((255, 255),) * 3)

    def test_lines_come_one_after_another_or_together(self):
        rows = "".join(f'<path d="M10 {y}H{x}" stroke="#000" stroke-width="4"/>' for x, y in ((290, 20), (50, 60), (110, 100)))
        pens = self.pens(self.draw(rows, duration=2, hold=1.5))
        self.assertEqual(self.draw(rows, duration=2, hold=1.5)["op"], 210)
        self.assertEqual(pens[0][0], 0)
        self.assertLess(pens[-1][1], 120)
        for (_, end), (start, _) in zip(pens, pens[1:]):
            self.assertAlmostEqual(end, start, places=2)
        half = Player(self.draw(rows, duration=2), pens[1][0] + 0.01).picture()
        self.assertEqual((half.getpixel((300, 40)), half.getpixel((60, 120))), ((0, 0, 0), (255, 255, 255)))
        together = self.pens(self.draw(rows, duration=2, overlap=1))
        self.assertEqual(len(set(together)), 1)

    def test_a_background_has_no_pen(self):
        lottie = self.draw('<rect width="300" height="200" fill="#eef"/><path d="M50 50h60v60h-60z" fill="#c00"/>')
        self.assertEqual(self.props["lines"], 1)
        self.assertEndsOn(lottie)

    def test_pen_settings(self):
        box = '<path d="M50 50h100v100h-100z" fill="#c00"/>'
        lottie = self.draw(box, line_color="#0F0", line_width=8)
        during = Player(lottie, self.pens(lottie)[0][1] + 0.01).picture()
        self.assertEqual((during.getpixel((97, 200)), during.getpixel((92, 200))), ((0, 255, 0), (255, 255, 255)))
        self.assertEndsOn(lottie)
        self.assertIn("hex colour", self.draw(box, line_color="greenish"))

    def test_sizes(self):
        lottie = self.draw('<path d="M99000-50500h2000v1000h-2000z" fill="#0aa"/>', 'viewBox="98500 -51000 3000 1990"', size=1000)
        self.assertEqual((lottie["w"], lottie["h"]), (1000, 664))       # even, for video
        self.assertEndsOn(lottie)
        self.assertEndsOn(self.draw('<path d="M.001.001h.02v.01h-.02z" fill="#a0a"/>', 'viewBox="0 0 .03 .02" width=".03" height=".02"'),
                          '<svg xmlns="http://www.w3.org/2000/svg" width="300" height="200"><path d="M10 10h200v100h-200z" fill="#a0a"/></svg>')

    def test_every_dash_has_a_name(self):
        """lottie-web, which most websites use, leaves out the whole shape otherwise."""
        text = json.dumps(self.draw('<path d="M10 10H200" stroke="#000" stroke-width="4" stroke-dasharray="9 5 2"/>'))
        self.assertEqual(text.count('"nm": "dash0"'), 2)        # the pen and the line
        self.assertEqual(text.count('"nm": "offset"'), 2)

    def test_nothing_to_draw_is_refused(self):
        for body in ("", '<rect width="9" height="9" display="none"/>'):
            self.assertIn("nothing to draw", self.draw(body))


if __name__ == "__main__":
    unittest.main()
