"""Unit tests for font.edit.metrics."""
import json
import os
import subprocess
import sys
import tempfile
import unittest

from fontTools.fontBuilder import FontBuilder
from fontTools.pens.boundsPen import BoundsPen
from fontTools.pens.t2CharStringPen import T2CharStringPen
from fontTools.ttLib import TTFont

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
ADAPTER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "adapter.py")
FONT = os.path.join(ROOT, "conformance", "fixtures", "font", "sample.ttf")


class FontMetricsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp.cleanup()

    def _invoke(self, settings, font=FONT):
        req = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "invoke",
            "params": {
                "capability": "font.edit.metrics@1",
                "inputs": {"font": {"path": font, "format": os.path.splitext(font)[1].lstrip(".")}},
                "settings": settings,
                "output_dir": self.tmp.name,
            },
        }
        proc = subprocess.run(
            [sys.executable, "-I", ADAPTER],
            input=json.dumps(req) + "\n",
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
        )
        return json.loads(proc.stdout.splitlines()[0])

    def test_scales_line_height_and_applies_tracking(self):
        with TTFont(FONT) as orig:
            orig_asc = orig["hhea"].ascent
            orig_desc = orig["hhea"].descent
            sample_glyph = next(g for g, (adv, _) in orig["hmtx"].metrics.items() if adv > 0 and g != ".notdef")
            orig_adv = orig["hmtx"].metrics[sample_glyph][0]

        resp = self._invoke({"line_height_scale": 1.25, "line_gap": 120, "tracking": 60})
        out = resp["result"]["outputs"]["font"]
        with TTFont(out["path"]) as mod:
            self.assertEqual(mod["hhea"].ascent, int(round(orig_asc * 1.25)))
            self.assertEqual(mod["hhea"].descent, int(round(orig_desc * 1.25)))
            self.assertEqual(mod["hhea"].lineGap, 120)
            self.assertEqual(mod["hmtx"].metrics[sample_glyph][0], orig_adv + 60)
            if "OS/2" in mod:
                self.assertTrue(bool(mod["OS/2"].fsSelection & (1 << 7)))
                self.assertGreaterEqual(mod["OS/2"].version, 4)

    def test_the_same_font_gives_the_same_file(self):
        """The font keeps its own date. A new one would make another file of every run."""
        out = self._invoke({"tracking": 20})["result"]["outputs"]["font"]
        with TTFont(FONT) as before, TTFont(out["path"]) as after:
            self.assertEqual(after["head"].modified, before["head"].modified)

    def _bounds(self, font, glyph):
        glyphs = font.getGlyphSet()
        pen = BoundsPen(glyphs)
        glyphs[glyph].draw(pen)
        return glyphs[glyph].width, pen.bounds

    def test_tracking_leaves_outlines_in_place_in_ttf_and_otf(self):
        def box(width, default):
            pen = T2CharStringPen(width if default is None else None, None)
            pen.moveTo((50, 0))
            pen.lineTo((width - 50, 0))
            pen.lineTo((width - 50, 700))
            pen.closePath()
            return pen.getCharString()

        otf = os.path.join(self.tmp.name, "box.otf")
        fb = FontBuilder(1000, isTTF=False)
        fb.setupGlyphOrder([".notdef", "A", "B"])
        fb.setupCharacterMap({65: "A", 66: "B"})
        # A states its width in its outline program. B leaves it to the font's default (0 here), as real fonts do.
        fb.setupCFF("Box", {}, {".notdef": T2CharStringPen(600, None).getCharString(),
                                "A": box(600, None), "B": box(500, True)}, {})
        fb.setupHorizontalMetrics({".notdef": (600, 0), "A": (600, 50), "B": (500, 50)})
        fb.setupHorizontalHeader(ascent=800, descent=-200)
        fb.setupNameTable({})
        fb.setupOS2()
        fb.setupPost()
        fb.save(otf)
        for path in (FONT, otf):
            out = self._invoke({"tracking": 100}, path)["result"]["outputs"]["font"]
            with TTFont(path) as before, TTFont(out["path"]) as after:
                for glyph in [before.getBestCmap()[65], before.getBestCmap()[66]]:
                    width, bounds = self._bounds(before, glyph)
                    self.assertEqual(self._bounds(after, glyph), (width + 100, bounds))
                    if "CFF " in after:
                        charstring = after["CFF "].cff.topDictIndex[0].CharStrings[glyph]
                        charstring.draw(BoundsPen(None))
                        self.assertEqual(charstring.width, width + 100)


if __name__ == "__main__":
    unittest.main()
