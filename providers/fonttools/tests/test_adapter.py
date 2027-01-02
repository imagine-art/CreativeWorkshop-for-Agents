"""Provider tests for fontTools adapter."""
import copy
import gzip
import io
import json
import math
import os
import random
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import unittest
import xml.etree.ElementTree as ET
import zipfile
from unittest import mock

import pathops
from fontTools.feaLib.builder import addOpenTypeFeaturesFromString
from fontTools.fontBuilder import FontBuilder
from fontTools.pens.areaPen import AreaPen
from fontTools.pens.boundsPen import BoundsPen
from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.pens.t2CharStringPen import T2CharStringPen
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.svgLib.path import parse_path
from fontTools.ttLib import TTCollection, TTFont, newTable
from fontTools.ttLib.tables.DefaultTable import DefaultTable
from fontTools.ttLib.tables._k_e_r_n import KernTable_format_0
from fontTools.ttLib.tables import otTables
from fontTools.ttLib.woff2 import WOFF2FlavorData

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
ADAPTER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "adapter.py")
FONT = os.path.join(ROOT, "conformance", "fixtures", "font", "sample.ttf")

SVG = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">{}</svg>'
SQUARE = SVG.format('<path d="M6 6h12v12H6z"/>')


class FontToolsTests(unittest.TestCase):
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

    def invoke(self, cap, font_path=FONT, settings=None):
        out_dir = tempfile.mkdtemp(dir=self.tmp)
        fmt = os.path.splitext(font_path)[1].lstrip(".")
        return self.call({"method": "invoke", "params": {
            "capability": cap, "settings": settings or {},
            "inputs": {"font": {"path": font_path, "format": fmt}}, "output_dir": out_dir,
        }})[0]

    def test_web_and_desktop_roundtrip(self):
        web = self.invoke("font.convert.web@1", settings={"format": "woff2"})["result"]["outputs"]["font"]
        self.assertEqual(web["format"], "woff2")
        desk = self.invoke("font.convert.desktop@1", font_path=web["path"])["result"]["outputs"]["font"]
        self.assertEqual(desk["format"], "ttf")

    def icon_font(self, codes, symbol=False):
        path = os.path.join(self.tmp, "icons.ttf")
        names = [".notdef", *(f"icon{code:x}" for code in codes)]
        builder = FontBuilder(1000)
        builder.setupGlyphOrder(names)
        builder.setupCharacterMap(dict(zip(codes, names[1:])))
        glyphs = {}
        for size, name in enumerate(names, 1):
            pen = TTGlyphPen(None)
            pen.moveTo((0, 0))
            pen.lineTo((size * 100, 0))
            pen.lineTo((size * 100, 500))
            pen.closePath()
            glyphs[name] = pen.glyph()
        builder.setupGlyf(glyphs)
        builder.setupHorizontalMetrics({name: (600, 0) for name in names})
        builder.setupHorizontalHeader(ascent=800, descent=-200)
        builder.setupNameTable({"familyName": "Icons", "styleName": "Regular"})
        builder.setupOS2()
        builder.setupPost()
        if symbol:      # how Wingdings stores its characters
            table = builder.font["cmap"].getcmap(3, 1)
            table.platEncID = 0
            builder.font["cmap"].tables = [table]
        builder.save(path)
        return path

    def outputs(self, *args, **kwargs):
        reply = self.invoke(*args, **kwargs)
        self.assertNotIn("error", reply)
        (output,) = reply["result"]["outputs"].values()
        return output

    def test_symbol_fonts_are_read(self):
        font = self.icon_font([0xF041, 0xF042, 0xF043], symbol=True)
        with open(self.outputs("font.inspect.coverage@1", font, {"text": "AZ\uf042"})["path"], encoding="utf-8") as f:
            report = json.load(f)
        self.assertEqual((report["covered"], report["missing"]), (["A", "\uf042"], ["Z"]))
        svg = self.outputs("font.convert.glyphs-to-svg@1", font, {"text": "AB"})
        self.assertEqual(svg["props"]["paths"], 2)
        for text in ("A", "\uf041"):
            with self.subTest(text=text):
                small = self.outputs("font.subset.characters@1", font, {"text": text, "format": "ttf"})
                with TTFont(small["path"]) as subset:
                    self.assertEqual(list(subset["cmap"].getcmap(3, 0).cmap), [0xF041])
                    self.assertEqual(len(subset.getGlyphOrder()), 2)
        self.assertIn("'Z'", self.invoke("font.subset.characters@1", font, {"text": "Z"})["error"]["message"])

    def test_subset_by_code_from_a_font_without_letters(self):
        font = self.icon_font([0x41, 0xE001, 0xE002])
        small = self.outputs("font.subset.characters@1", font, {"text": "ABC", "unicodes": "U+E002", "format": "ttf"})
        with TTFont(small["path"]) as subset:
            self.assertEqual(list(subset.getBestCmap()), [0xE002])
        for settings, message in (({"text": "XYZ", "unicodes": "U+E002"}, "'XYZ'"),
                                  ({"text": "", "unicodes": "stars"}, "U+0041")):
            with self.subTest(settings=settings):
                self.assertIn(message, self.invoke("font.subset.characters@1", font, settings)["error"]["message"])
        # a font with letters still gets the default ones too
        both = self.outputs("font.subset.characters@1", FONT, {"text": "ABC", "unicodes": "U+0061", "format": "ttf"})
        with TTFont(both["path"]) as subset:
            self.assertEqual(sorted(map(chr, subset.getBestCmap())), list("ABCa"))

    def test_collections_name_their_fonts(self):
        path = os.path.join(self.tmp, "family.ttc")
        collection = TTCollection()
        collection.fonts = [TTFont(FONT), TTFont(self.icon_font([0xE001]))]
        collection.save(path)
        for cap in ("font.inspect.metadata@1", "font.convert.web@1", "font.edit.rename@1"):
            with self.subTest(cap):
                message = self.invoke(cap, path)["error"]["message"]
                self.assertIn("collection of 2 fonts (Workshop Sample", message)
                self.assertIn("Icons", message)

    def test_renaming_sets_the_marks_for_bold_and_italic(self):
        path = FONT
        for style, selection, mac in (("Bold", 1 << 5, 1), ("Italic", 1, 2), ("bold italic", 1 << 5 | 1, 3),
                                      ("Black Italic", 1, 2), ("Light", 1 << 6, 0), ("Regular", 1 << 6, 0)):
            with self.subTest(style=style):
                path = self.outputs("font.edit.rename@1", path, {"family": "Demo", "style": style})["path"]
                with TTFont(path) as font:
                    self.assertEqual(font["OS/2"].fsSelection & 0b1100001, selection)
                    self.assertEqual(font["head"].macStyle, mac)

    def test_rename_needs_a_name(self):
        self.assertIn("family name is empty", self.invoke("font.edit.rename@1", settings={"family": " "})["error"]["message"])

    def test_static_instance_pins_unspecified_axes_at_defaults(self):
        path = os.path.join(self.tmp, "variable.ttf")
        with TTFont(FONT) as font:
            builder = FontBuilder(font=font)
            builder.setupFvar([("wght", 100, 400, 900, "Weight"), ("wdth", 50, 100, 150, "Width")], [])
            builder.setupGvar({})
            builder.save(path)
        result = self.invoke("font.instance.static@1", path, {"axes": "wght=700"})["result"]["outputs"]["font"]
        with TTFont(result["path"]) as static:
            self.assertNotIn("fvar", static)
            self.assertEqual(static["OS/2"].usWeightClass, 700)

    def test_static_instance_rejects_unusable_axes(self):
        path = os.path.join(self.tmp, "variable.ttf")
        with TTFont(FONT) as font:
            builder = FontBuilder(font=font)
            builder.setupFvar([("wdth", 50, 100, 150, "Width")], [])
            builder.setupGvar({})
            builder.save(path)
        for axes, message in (("WDTH=80", "no axis WDTH"), ("wdth:80", "axis=value"), ("80", "axis=value")):
            with self.subTest(axes=axes):
                response = self.invoke("font.instance.static@1", path, {"axes": axes})
                self.assertIn(message, response["error"]["message"])
        self.assertIn("result", self.invoke("font.instance.static@1", path))

    def variable(self, axes, instances=(), names=()):
        path = os.path.join(self.tmp, "named.ttf")
        with TTFont(FONT) as font:
            builder = FontBuilder(font=font)
            builder.setupNameTable({"familyName": "Demo", "styleName": "Regular"})
            for name_id, language, text in names:
                font["name"].setName(text, name_id, 3, 1, language)
            builder.setupFvar(axes, [{"location": place, "stylename": style} for style, place in instances])
            builder.setupGvar({})
            builder.save(path)
        return path

    def test_static_instances_are_named_for_their_style(self):
        path = self.variable(
            [("wght", 100, 400, 900, "Weight"), ("wdth", 50, 100, 150, "Width")],
            [("Bold", {"wght": 700, "wdth": 100}), ("Light Italic", {"wght": 300, "wdth": 100}),
             ("Condensed Bold", {"wght": 700, "wdth": 50})],
            [(1, 0x411, "Old Name"), (25, 0x409, "DemoVariable")])
        for axes, linked, style, ps in (
                ("wght=700", ("Demo", "Bold"), "Bold", "Demo-Bold"),
                ("wght=300", ("Demo Light", "Italic"), "Light Italic", "Demo-LightItalic"),
                ("wght=700,wdth=50", ("Demo Condensed Bold", "Regular"), "Condensed Bold", "Demo-CondensedBold"),
                ("wght=650", ("Demo wght650", "Regular"), "wght650", "Demo-wght650")):
            with self.subTest(axes=axes):
                result = self.invoke("font.instance.static@1", path, {"axes": axes})["result"]["outputs"]["font"]
                with TTFont(result["path"]) as font:
                    name = font["name"].getDebugName
                    self.assertEqual((name(1), name(2)), linked)     # the four styles every app can group
                    self.assertEqual((name(16), name(17), name(4), name(6)), ("Demo", style, f"Demo {style}", ps))
                    self.assertNotIn("Old Name", {record.toUnicode() for record in font["name"].names})
                    self.assertIsNone(name(25))
                    self.assertEqual(bool(font["OS/2"].fsSelection & 1 << 5), linked[1] == "Bold")
                    self.assertEqual(bool(font["head"].macStyle & 0b10), linked[1] == "Italic")
                meta = self.invoke("font.inspect.metadata@1", result["path"])["result"]["outputs"]["metadata"]
                self.assertEqual(meta["props"]["family"], "Demo")

    def test_a_static_instance_at_the_default_keeps_its_names(self):
        path = self.variable([("wght", 100, 400, 900, "Weight")], [("Book", {"wght": 400})])
        result = self.invoke("font.instance.static@1", path)["result"]["outputs"]["font"]
        with TTFont(result["path"]) as font:
            self.assertEqual([font["name"].getDebugName(i) for i in (1, 2)], ["Demo", "Regular"])

    def test_static_instance_refuses_what_the_font_cannot_do(self):
        path = self.variable([("wght", 300, 400, 700, "Weight")])
        for font, axes, message in ((path, "wght=900", "wght goes from 300 to 700"),
                                    (path, "wght=nan", "wght goes from 300 to 700"),
                                    (FONT, "wght=700", "not a variable font")):
            with self.subTest(axes=axes, font=font):
                response = self.invoke("font.instance.static@1", font, {"axes": axes})
                self.assertIn(message, response["error"]["message"])

    def test_the_default_weight_works_when_the_font_starts_heavier(self):
        path = self.variable([("wght", 500, 600, 900, "Weight")], [("Medium", {"wght": 500})])
        result = self.invoke("font.instance.static@1", path, {"axes": "wght=400"})["result"]["outputs"]["font"]
        with TTFont(result["path"]) as font:
            self.assertEqual((font["OS/2"].usWeightClass, font["name"].getDebugName(17)), (500, "Medium"))

    def test_outline_conversion_keeps_names_metrics_and_features(self):
        path = os.path.join(self.tmp, "featured.ttf")
        with TTFont(FONT) as font:
            font["name"].setName("Test license", 13, 3, 1, 0x409)
            first = font.getGlyphOrder()[1]
            FontBuilder(font=font).addOpenTypeFeatures(f"feature kern {{ pos {first} {first} -20; }} kern;")
            font.save(path)
            ascent = font["OS/2"].usWinAscent
        for target in ("otf", "ttf"):
            path = self.invoke("font.convert.outlines@1", path, {"target": target})["result"]["outputs"]["font"]["path"]
            with TTFont(path) as converted:
                self.assertEqual("CFF " in converted, target == "otf")
                self.assertIn("GPOS", converted)
                self.assertEqual(converted["name"].getDebugName(13), "Test license")
                self.assertEqual(converted["OS/2"].usWinAscent, ascent)

    def test_coverage_lists_every_codepoint(self):
        path = os.path.join(self.tmp, "many.ttf")
        with TTFont(FONT) as font:
            font.getBestCmap().update(dict.fromkeys(range(0x400, 0x500), "A"))
            font.save(path)
        coverage = self.invoke("font.inspect.coverage@1", path)["result"]["outputs"]["coverage"]
        with open(coverage["path"], encoding="utf-8") as f:
            report = json.load(f)
        self.assertEqual(len(report["codepoints_hex"]), report["codepoint_count"])
        self.assertEqual(report["sample_checked"], "ABC")

    def test_subset_of_an_otf_font_is_named_otf(self):
        otf = self.invoke("font.convert.outlines@1", settings={"target": "otf"})["result"]["outputs"]["font"]["path"]
        for source, expected in ((otf, "otf"), (FONT, "ttf")):
            font = self.invoke("font.subset.characters@1", source, {"text": "A", "format": "ttf"})["result"]["outputs"]["font"]
            self.assertEqual((font["format"], os.path.splitext(font["path"])[1]), (expected, f".{expected}"))

    def test_subset_refuses_letters_the_font_does_not_have(self):
        for settings, message in (({"text": "A\u4f60B\u597d"}, "does not have these characters: '\u4f60\u597d'"),
                                  ({"text": "A\ue000"}, "does not have these characters: " + repr("\ue000")),
                                  ({"text": "", "unicodes": "U+4E00-4EFF"}, "none of the characters"),
                                  ({"text": "", "unicodes": ""}, "none of the characters")):
            with self.subTest(settings=settings):
                response = self.invoke("font.subset.characters@1", settings=settings)
                self.assertIn(message, response["error"]["message"])

    def test_subset_allows_line_breaks_and_gaps_in_ranges(self):
        for settings in ({"text": "A\r\n\tB\ufe0f\u200d"}, {"text": "A", "unicodes": "U+0041-4EFF"}):
            with self.subTest(settings=settings):
                self.assertIn("result", self.invoke("font.subset.characters@1", settings=settings))

    def test_rename_leaves_no_old_names(self):
        path = os.path.join(self.tmp, "localized.ttf")
        with TTFont(FONT) as font:
            font["name"].setName("Old Name", 1, 1, 0, 0)
            font["name"].setName("Old Name", 4, 3, 1, 0x411)
            for name_id in (3, 21, 25):
                font["name"].setName("Old Name", name_id, 3, 1, 0x409)
            font.save(path)
        renamed = self.invoke("font.edit.rename@1", path, {"family": "New", "style": "Bold"})["result"]["outputs"]["font"]
        with TTFont(renamed["path"]) as font:
            names = {r.toUnicode() for r in font["name"].names if r.nameID in (1, 3, 4, 21, 25)}
        self.assertEqual(names, {"New", "New Bold", "New-Bold"})

    def test_contours_of_control_points_alone_become_postscript_curves(self):
        from fontTools.pens.areaPen import AreaPen
        from fontTools.pens.boundsPen import BoundsPen
        from fontTools.pens.ttGlyphPen import TTGlyphPen

        path = os.path.join(self.tmp, "dots.ttf")
        with TTFont(FONT) as font:
            name = font.getBestCmap()[ord("o")]
            pen = TTGlyphPen(None)
            # TrueType lets a circle consist of the corners of a square around it.
            pen.qCurveTo((100, 0), (100, 600), (700, 600), (700, 0), None)
            pen.closePath()
            pen.qCurveTo((300, 200), (500, 200), (500, 400), (300, 400), None)
            pen.closePath()
            font["glyf"][name] = pen.glyph()
            font.save(path)
        reply = self.invoke("font.convert.outlines@1", path, {"target": "otf"})
        self.assertIn("result", reply, reply)
        measured = []
        for file in (path, reply["result"]["outputs"]["font"]["path"]):
            with TTFont(file) as font:
                glyphs, glyph = font.getGlyphSet(), font.getBestCmap()[ord("o")]
                area, bounds = AreaPen(glyphs), BoundsPen(glyphs)
                glyphs[glyph].draw(area)
                glyphs[glyph].draw(bounds)
                measured.append((abs(area.value), bounds.bounds))
        self.assertAlmostEqual(measured[0][0], measured[1][0], delta=measured[0][0] * 0.01)
        for was, now in zip(measured[0][1], measured[1][1]):
            self.assertAlmostEqual(was, now, delta=2)

    def test_rename_reaches_the_names_inside_postscript_outlines(self):
        otf = self.invoke("font.convert.outlines@1", settings={"target": "otf"})["result"]["outputs"]["font"]["path"]
        for family, ps, full, inner in (
                ("New", "New-Bold", "New Bold", "New"),
                ("Zo\u00eb Sans", "ZoSans7eceb023-Bold", "Zo\u00eb Sans Bold", "Zo\u00eb Sans"),
                ("\u062e\u0648\u0634", "Font80d781c8-Bold", "Font80d781c8-Bold", "Font80d781c8-Bold")):
            with self.subTest(family=family):
                renamed = self.invoke("font.edit.rename@1", otf, {"family": family, "style": "Bold"})
                with TTFont(renamed["result"]["outputs"]["font"]["path"]) as font:
                    cff = font["CFF "].cff
                    self.assertEqual((cff.fontNames, cff[0].FullName, cff[0].FamilyName), ([ps], full, inner))
                    self.assertEqual(font["name"].getDebugName(6), ps)
                    self.assertEqual(font["name"].getDebugName(1), family)
                    self.assertEqual(len(cff[0].CharStrings), len(font.getGlyphOrder()))

    def test_postscript_names_are_valid_and_tell_fonts_apart(self):
        named = [("\u6b22\u8fce", "Regular"), ("\u4f60\u597d", "Regular"), ("New", "\u7c97\u4f53"), ("New", "Regular"),
                 ("\u0416-1", "\u041a\u0443\u0440\u0441\u0438\u0432"), ("\u0416" * 200, "Bold" * 40)]
        found = set()
        for family, style in named:
            renamed = self.invoke("font.edit.rename@1", settings={"family": family, "style": style})
            with TTFont(renamed["result"]["outputs"]["font"]["path"]) as font:
                ps, unique = (font["name"].getDebugName(i) for i in (6, 3))
            self.assertRegex(ps, r"^[A-Za-z0-9][A-Za-z0-9-]{0,62}$")
            found.add((ps, unique))
        self.assertEqual(len({ps for ps, _ in found}), len(named))
        self.assertEqual(len({unique for _, unique in found}), len(named))

    def test_fonts_named_in_another_script_can_change_outlines(self):
        path = self.invoke("font.edit.rename@1", settings={"family": "\u6b22\u8fce", "style": "Regular"})
        for target in ("otf", "ttf"):
            path = path["result"]["outputs"]["font"]["path"]
            path = self.invoke("font.convert.outlines@1", path, {"target": target})
            with TTFont(path["result"]["outputs"]["font"]["path"]) as font:
                self.assertEqual(font["name"].getDebugName(1), "\u6b22\u8fce")
                self.assertTrue(font["name"].getDebugName(6).isascii())

    def test_metadata_coverage_rename_subset_and_svg(self):
        meta = self.invoke("font.inspect.metadata@1")["result"]["outputs"]["metadata"]
        self.assertGreater(meta["props"]["glyph_count"], 3)

        cov = self.invoke("font.inspect.coverage@1", settings={"text": "ABC"})["result"]["outputs"]["coverage"]
        self.assertTrue(cov["props"]["all_covered"])

        renamed = self.invoke("font.edit.rename@1", settings={"family": "Studio Sans", "style": "Bold"})["result"]["outputs"]["font"]
        meta2 = self.invoke("font.inspect.metadata@1", font_path=renamed["path"])["result"]["outputs"]["metadata"]
        self.assertEqual(meta2["props"]["family"], "Studio Sans")

        sub = self.invoke("font.subset.characters@1", settings={"text": "A", "unicodes": "", "format": "woff2"})["result"]["outputs"]["font"]
        self.assertLess(sub["props"]["glyphs_after"], sub["props"]["glyphs_before"])

        svg = self.invoke("font.convert.glyphs-to-svg@1", settings={"text": "AB"})["result"]["outputs"]["vector"]
        with open(svg["path"], encoding="utf-8") as f:
            self.assertIn("<path", f.read())
        boxes = self.invoke("font.convert.glyphs-to-svg@1", settings={"text": "A\u4f60B\u597d"})
        self.assertIn("does not have these characters: '\u4f60\u597d'", boxes["error"]["message"])

        static = self.invoke("font.instance.static@1")["result"]["outputs"]["font"]
        self.assertTrue(os.path.isfile(static["path"]))

    def shaping_font(self, flavor=None, full_metrics=False, without=(), extra=None, features=""):
        """A font that joins Arabic letters, kerns T and o, and raises V, so shaping shows in the output. The code points
        in without are left out of its character map; extra maps more code points to glyphs of their own, and features
        adds feature code."""
        names = [".notdef", "space", "T", "o", "V", "kaf", "kaf.init", "teh", "teh.medi", "alef", "alef.fina", "beh",
                 "alef-hebrew", "bet-hebrew", "two", "q", "x", "one-arabic", "two-arabic", "numeral-sign", "tonos",
                 "f", "i", "f_i", "fatha", "one-urdu", "two-urdu", "parenleft", "parenright", "exclam", "comma",
                 "tatweel", "beh.fina", "sheva"] + list((extra or {}).values())
        codes = {0x20: "space", 0x54: "T", 0x6F: "o", 0x56: "V", 0x06A9: "kaf", 0x062A: "teh", 0x0627: "alef",
                 0x0628: "beh", 0x05D0: "alef-hebrew", 0x05D1: "bet-hebrew", 0x32: "two", 0x71: "q", 0x78: "x",
                 0x0661: "one-arabic", 0x0662: "two-arabic", 0x0375: "numeral-sign", 0x0384: "tonos",
                 0x66: "f", 0x69: "i", 0x064E: "fatha", 0x06F1: "one-urdu", 0x06F2: "two-urdu", 0x28: "parenleft",
                 0x29: "parenright", 0x21: "exclam", 0x2C: "comma", 0x0640: "tatweel", 0x05B0: "sheva"}
        codes = {code: name for code, name in {**codes, **(extra or {})}.items() if code not in without}
        builder = FontBuilder(1000)
        builder.setupGlyphOrder(names)
        builder.setupCharacterMap(codes)
        glyphs = {}
        for size, name in enumerate(names, 1):        # each glyph a box of its own height, so each path tells its glyph
            pen = TTGlyphPen(None)
            if name in ("fatha", "sheva"):            # a small mark, set on a letter by its anchor; each its own shape
                width, height = (200, 200) if name == "fatha" else (300, 100)
                pen.moveTo((0, 0))
                pen.lineTo((width, 0))
                pen.lineTo((width, height))
                pen.lineTo((0, height))
                pen.closePath()
            elif name == "q":                         # reaches left of the origin and far below the descender
                pen.moveTo((-100, -600))
                pen.lineTo((400, -600))
                pen.lineTo((400, 0))
                pen.lineTo((-100, 0))
                pen.closePath()
            elif name != "space":
                pen.moveTo((0, 0))
                pen.lineTo((500, 0))
                pen.lineTo((500, size * 40))
                pen.lineTo((0, size * 40))
                pen.closePath()
            glyphs[name] = pen.glyph()
        builder.setupGlyf(glyphs)
        metrics = {name: (600, -100 if name == "q" else 0) for name in names}      # the left edge of each outline
        builder.setupHorizontalMetrics(metrics)
        builder.setupHorizontalHeader(ascent=800, descent=-200)
        builder.setupNameTable({"familyName": "Shaping", "styleName": "Regular"})
        builder.setupOS2()
        builder.setupPost()
        addOpenTypeFeaturesFromString(builder.font, """
            languagesystem DFLT dflt; languagesystem latn dflt; languagesystem arab dflt; languagesystem hebr dflt;
            feature kern { pos T o -200; pos V <30 150 0 0>; } kern;
            feature init { sub kaf by kaf.init; } init;
            feature medi { sub teh by teh.medi; } medi;
            feature fina { sub alef by alef.fina; sub beh by beh.fina; } fina;
            feature ccmp { sub x by .notdef; } ccmp;
            feature liga { sub f i by f_i; } liga;
            markClass fatha <anchor 0 0> @ABOVE;
            markClass sheva <anchor 0 0> @BELOW;
            feature mark { pos base beh <anchor 250 700> mark @ABOVE; pos base beh <anchor 250 -100> mark @BELOW; } mark;
        """ + features)
        if full_metrics:        # every glyph's width written out, as some fonts store it, instead of the short form
            builder.font.recalcBBoxes = False
            builder.font["hhea"].numberOfHMetrics = len(names)
            table = DefaultTable("hmtx")
            table.data = struct.pack(">" + "Hh" * len(names), *[value for name in names for value in metrics[name]])
            builder.font["hmtx"] = table
        path = os.path.join(tempfile.mkdtemp(dir=self.tmp), "shaping." + (flavor or "ttf"))
        builder.font.flavor = flavor
        builder.save(path)
        return path

    def exported(self, font, text):
        """The glyphs of the exported SVG from left to right, each with where it is placed."""
        reply = self.invoke("font.convert.glyphs-to-svg@1", font, {"text": text})
        self.assertNotIn("error", reply, reply)
        with TTFont(font) as source:
            glyph_set = source.getGlyphSet()
            shapes = {}
            for name in source.getGlyphOrder():
                pen = SVGPathPen(glyph_set)
                glyph_set[name].draw(pen)
                shapes.setdefault(pen.getCommands(), name)
        with open(reply["result"]["outputs"]["vector"]["path"], encoding="utf-8") as f:
            paths = re.findall(r'<path d="([^"]*)" transform="translate\(([-\d.]+), ([-\d.]+)\)', f.read())
        return [(shapes[d], float(x), float(y)) for d, x, y in paths]

    def test_glyph_export_joins_arabic_letters_and_reads_from_the_right(self):
        # the Urdu word for book: kaf, teh, alef, beh. Alef never joins the letter after it, so beh stands alone
        names = [name for name, _, _ in self.exported(self.shaping_font(), "\u06a9\u062a\u0627\u0628")]
        self.assertEqual(names, ["beh", "alef.fina", "teh.medi", "kaf.init"])

    def test_glyph_export_reads_hebrew_from_the_right(self):
        names = [name for name, _, _ in self.exported(self.shaping_font(), "\u05d0\u05d1")]
        self.assertEqual(names, ["bet-hebrew", "alef-hebrew"])

    def test_glyph_export_keeps_the_kerning_and_offsets_of_the_font(self):
        (t, tx, ty), (o, ox, oy) = self.exported(self.shaping_font(), "To")
        self.assertEqual((t, o, tx, ox, ty, oy), ("T", "o", 0, 400, 800, 800))     # o moves 200 units under the T
        ((v, vx, vy),) = self.exported(self.shaping_font(), "V")
        self.assertEqual((v, vx, vy), ("V", 30, 650))                                 # V moves 30 right and 150 up

    def test_glyph_export_reads_web_fonts_as_before(self):
        for flavor in ("woff", "woff2"):
            with self.subTest(flavor=flavor):
                self.assertEqual(self.exported(self.shaping_font(flavor), "To"), self.exported(self.shaping_font(), "To"))

    def test_glyph_export_draws_the_ligatures_of_the_font(self):
        reply = self.invoke("font.convert.glyphs-to-svg@1", self.shaping_font(), {"text": "fi"})
        self.assertEqual([name for name, _, _ in self.exported(self.shaping_font(), "fi")], ["f_i"])
        self.assertEqual((reply["result"]["outputs"]["vector"]["props"]["characters"],
                          reply["result"]["outputs"]["vector"]["props"]["paths"]), (2, 1))

    def test_glyph_export_sets_a_mark_on_its_letter_and_keeps_it_in_the_picture(self):
        # fatha sits on beh at the anchor (250, 700); its top, at 900, is above the ascender at 800
        placed = {name: (x, y) for name, x, y in self.exported(self.shaping_font(), "\u0628\u064e")}
        self.assertEqual(placed, {"beh": (0, 800), "fatha": (250, 100)})
        reply = self.invoke("font.convert.glyphs-to-svg@1", self.shaping_font(), {"text": "\u0628\u064e"})
        self.assertEqual(reply["result"]["outputs"]["vector"]["props"]["viewBox"], "0 -100 600 1100", reply)

    def test_glyph_export_takes_the_invisible_joiners_urdu_uses(self):
        # a zero-width non-joiner keeps kaf from joining teh; it has no glyph of its own and draws nothing
        names = [name for name, _, _ in self.exported(self.shaping_font(), "\u06a9\u200c\u062a\u0627\u0628")]
        self.assertEqual(names, ["beh", "alef.fina", "teh", "kaf"])
        self.assertEqual([name for name, _, _ in self.exported(self.shaping_font(), "T\U000e0100")], ["T"])

    def test_glyph_export_refuses_visible_characters_the_font_lacks(self):
        reply = self.invoke("font.convert.glyphs-to-svg@1", self.shaping_font(), {"text": "T\u0600"})
        self.assertIn("does not have these characters: '\\u0600'", reply.get("error", {}).get("message", ""), reply)
        # a Hangul filler may be left out of a font, but HarfBuzz draws it, so a font without one would draw a box
        reply = self.invoke("font.convert.glyphs-to-svg@1", self.shaping_font(), {"text": "T\u3164"})
        self.assertIn("does not have these characters: '\u3164'", reply.get("error", {}).get("message", ""), reply)

    def test_glyph_export_refuses_a_letter_the_font_turns_into_an_empty_box(self):
        reply = self.invoke("font.convert.glyphs-to-svg@1", self.shaping_font(), {"text": "Tx"})
        self.assertIn("empty box", reply.get("error", {}).get("message", ""), reply)

    def test_glyph_export_reads_latin_with_an_arabic_digit_from_the_left(self):
        for text, order in (("T \u0661", ["T", "one-arabic"]), ("\u0661 2", ["one-arabic", "two"])):
            with self.subTest(text=text):
                self.assertEqual([name for name, _, _ in self.exported(self.shaping_font(), text)], order)

    def test_glyph_export_lays_every_run_of_a_right_to_left_line_from_the_right(self):
        # two Greek signs with no direction of their own, after a Hebrew letter, follow the line's direction
        names = [name for name, _, _ in self.exported(self.shaping_font(), "\u05d0\u0375\u0384")]
        self.assertEqual(names, ["tonos", "numeral-sign", "alef-hebrew"])

    def test_glyph_export_takes_direction_marks_without_counting_them(self):
        urdu, digits = "\u06a9\u062a\u0627\u0628", "\u0661 \u0662"
        for text, mark in ((urdu, "\u200e"), ("To", "\u200f"), (digits, "\u200f"), ("\u061cTo", ""), ("\u180e" + urdu, "")):
            with self.subTest(text=text + mark):
                self.assertEqual(self.exported(self.shaping_font(), text + mark),
                                 self.exported(self.shaping_font(), text.replace("\u061c", "").replace("\u180e", "")))

    def test_glyph_export_draws_the_symbols_of_a_symbol_font(self):
        # Wingdings keeps its symbols at U+F020 and up; U+00AD is one of them there, not a soft hyphen to hide
        self.assertEqual([name for name, _, _ in self.exported(self.icon_font([0xF041, 0xF0AD], symbol=True), "A\u00ad")],
                         ["iconf041", "iconf0ad"])
        # some symbol fonts keep a letter where it is; that one wins, as it always has here
        self.assertEqual([name for name, _, _ in self.exported(self.icon_font([0x41, 0xF041], symbol=True), "A")],
                         ["icon41"])
        # a symbol font draws every character it maps, even one HarfBuzz would hide in text
        self.assertEqual([name for name, _, _ in self.exported(self.icon_font([0x41, 0xAD], symbol=True), "A\u00ad")],
                         ["icon41", "iconad"])

    def test_glyph_export_names_an_invisible_character_a_symbol_font_lacks(self):
        # a symbol font draws every character it is given, so a joiner it does not map is named, as it always was
        for text in ("A\u200c", "\u200c"):
            with self.subTest(text=text):
                reply = self.invoke("font.convert.glyphs-to-svg@1", self.icon_font([0x41], symbol=True), {"text": text})
                self.assertIn("does not have these characters: '\\u200c'", reply.get("error", {}).get("message", ""),
                              reply)

    def test_glyph_export_reads_the_unicode_table_when_a_font_has_a_symbol_table_too(self):
        path = self.icon_font([0x41, 0x42])
        with TTFont(path) as font:
            symbols = font["cmap"].getcmap(3, 1).__class__(4)
            symbols.platformID, symbols.platEncID, symbols.language = 3, 0, 0
            symbols.cmap = {0x41: "icon42", 0xF041: "icon42"}
            font["cmap"].tables.append(symbols)
            both = os.path.join(tempfile.mkdtemp(dir=self.tmp), "both.ttf")
            font.save(both)
        self.assertEqual([name for name, _, _ in self.exported(both, "A")], ["icon41"])

    def test_glyph_export_draws_nothing_for_a_joiner_in_a_font_whose_space_has_ink(self):
        self.assertEqual([name for name, _, _ in self.exported(self.icon_font([0x20, 0x41]), "A\u200c")], ["icon41"])

    def test_glyph_export_shapes_each_script_on_its_own(self):
        # a Hebrew word, then the Urdu word for book: both read from the right, and the Urdu letters still join
        names = [name for name, _, _ in self.exported(self.shaping_font(), "\u05d0\u05d1 \u06a9\u062a\u0627\u0628")]
        self.assertEqual(names, ["beh", "alef.fina", "teh.medi", "kaf.init", "bet-hebrew", "alef-hebrew"])

    def test_glyph_export_lays_out_a_line_of_two_directions(self):
        font = self.shaping_font()
        cases = {   # text: drawn glyphs from left to right, as (name, x); every advance is 600, and T o kern by -200
            "\u06a9\u062a\u0627\u0628 \u06f1\u06f2": [("one-urdu", 0), ("two-urdu", 600), ("beh", 1800),
                                                   ("alef.fina", 2400), ("teh.medi", 3000), ("kaf.init", 3600)],
            "\u06a9\u062a\u0627\u0628 2": [("two", 0), ("beh", 1200), ("alef.fina", 1800), ("teh.medi", 2400),
                                         ("kaf.init", 3000)],
            "\u06a9\u062a\u0627\u0628 To": [("T", 0), ("o", 400), ("beh", 1600), ("alef.fina", 2200), ("teh.medi", 2800),
                                          ("kaf.init", 3400)],
            "To \u06a9\u062a\u0627\u0628 o": [("T", 0), ("o", 400), ("beh", 1600), ("alef.fina", 2200),
                                            ("teh.medi", 2800), ("kaf.init", 3400), ("o", 4600)],
            "\u06a9\u062a\u0627\u0628 To!": [("exclam", 0), ("T", 600), ("o", 1000), ("beh", 2200), ("alef.fina", 2800),
                                           ("teh.medi", 3400), ("kaf.init", 4000)],
            "\u06a9\u062a\u0627\u0628 (To)": [("parenleft", 0), ("T", 600), ("o", 1000), ("parenright", 1600),
                                            ("beh", 2800), ("alef.fina", 3400), ("teh.medi", 4000), ("kaf.init", 4600)],
            "\u06a9\u200c\u062a\u0627\u0628 2": [("two", 0), ("beh", 1200), ("alef.fina", 1800), ("teh", 2400),
                                                ("kaf", 3000)],
            "\u05d0\u05d1 T": [("T", 0), ("bet-hebrew", 1200), ("alef-hebrew", 1800)],
            "\u0661\u0662 \u0661": [("one-arabic", 0), ("one-arabic", 1200), ("two-arabic", 1800)],
            "\u06a9\u062a\u0627\u0628 \u06f1,\u06f2": [("one-urdu", 0), ("comma", 600), ("two-urdu", 1200), ("beh", 2400),
                                                     ("alef.fina", 3000), ("teh.medi", 3600), ("kaf.init", 4200)],
            "T\u202b\u05d0\u05d1\u202c o": [("T", 0), ("bet-hebrew", 600), ("alef-hebrew", 1200), ("o", 2400)],
            "\u200e\u06a9\u062a\u0627\u0628": [("beh", 0), ("alef.fina", 600), ("teh.medi", 1200), ("kaf.init", 1800)],
            "\u06a9\u062a\u0627\u0628 ": [("beh", 600), ("alef.fina", 1200), ("teh.medi", 1800), ("kaf.init", 2400)],
            "2 \u06a9\u062a\u0627\u0628": [("beh", 0), ("alef.fina", 600), ("teh.medi", 1200), ("kaf.init", 1800),
                                         ("two", 3000)],
            "\u200c\u06a9\u062a\u0627\u0628": [("beh", 0), ("alef.fina", 600), ("teh.medi", 1200), ("kaf.init", 1800)],
            "\u06a9\u062a\u0627\u0628\u200c": [("beh", 0), ("alef.fina", 600), ("teh.medi", 1200), ("kaf.init", 1800)],
        }
        for text, want in cases.items():
            with self.subTest(text=text):
                self.assertEqual([(name, x) for name, x, _ in self.exported(font, text)], want)
        # a mark stays on its letter when Latin follows; fatha sits at the anchor (250, 700)
        placed = {name: (x, y) for name, x, y in self.exported(font, "\u0628\u064e To")}
        self.assertEqual(placed, {"T": (0, 800), "o": (400, 800), "beh": (1600, 800), "fatha": (1850, 100)})

    def test_glyph_export_keeps_shaping_inside_each_direction(self):
        # U+061C is a strong right-to-left mark: it splits the line, so nothing joins, ligates or kerns across it
        font = self.shaping_font()
        self.assertEqual([(name, x) for name, x, _ in self.exported(font, "f\u061ci")], [("f", 0), ("i", 600)])
        self.assertEqual([(name, x) for name, x, _ in self.exported(font, "T\u061co")], [("T", 0), ("o", 600)])

    def test_glyph_export_keeps_a_run_whole_across_characters_the_bidi_algorithm_removes(self):
        # a soft hyphen and a zero-width joiner are removed from the bidi algorithm's view, but must not split a run
        font = self.shaping_font()
        self.assertEqual(self.exported(font, "T\u00ado"), self.exported(font, "To"))      # still kerned
        self.assertEqual([name for name, _, _ in self.exported(font, "\u0628\u200d\u0628")], ["beh.fina", "beh"])

    def test_glyph_export_lets_joining_see_past_a_direction_change(self):
        font = self.shaping_font()
        # a zero-width joiner after Latin still makes the alef after it take its final form
        self.assertEqual([name for name, _, _ in self.exported(font, "T\u200d\u0627")], ["T", "alef.fina"])
        # a tatweel, which has no script, joins the beh after it even when it sits with the Hebrew
        self.assertEqual([name for name, _, _ in self.exported(font, "\u05d0 \u0640\u0628")],
                         ["beh.fina", "tatweel", "alef-hebrew"])
        # kaf joins teh across a left-to-right mark, which is transparent to joining though it splits the runs
        self.assertEqual([name for name, _, _ in self.exported(font, "\u06a9\u200e\u062a")], ["teh", "kaf.init"])
        # letters on either side of embedding controls still join (UAX #9 section 6.1 shapes by original adjacency)
        self.assertEqual([name for name, _, _ in self.exported(font, "\u06a9\u202b\u0627\u202c\u0628")],
                         ["beh", "alef.fina", "kaf.init"])

    def test_glyph_export_keeps_a_mark_on_its_letter_past_a_hidden_character(self):
        # fatha sits at beh's anchor (250, 700) with a joiner or the Arabic letter mark between them
        for text in ("\u0628\u200c\u064e", "\u0628\u061c\u064e"):
            with self.subTest(text=text):
                placed = {name: (x, y) for name, x, y in self.exported(self.shaping_font(), text)}
                self.assertEqual(placed, {"beh": (0, 800), "fatha": (250, 100)})

    def test_glyph_export_keeps_a_mark_newer_than_its_unicode_data_on_its_letter(self):
        # U+10EFC (Unicode 16) is an Arabic mark Python 3.12 does not know; on a Hebrew letter it is still a mark
        font = self.shaping_font(extra={0x10EFC: "mark-new"}, features="""
            markClass mark-new <anchor 0 0> @NEW;
            feature mark { pos base alef-hebrew <anchor 250 700> mark @NEW; } mark;""")
        placed = {name: (x, y) for name, x, y in self.exported(font, "\u05d0\U00010efc")}
        self.assertEqual(placed, {"alef-hebrew": (0, 800), "mark-new": (250, 100)})

    def test_glyph_export_keeps_a_mark_of_another_script_on_its_letter(self):
        # a Hebrew point on an Arabic letter stays on it: the anchor is at (250, -100)
        placed = {name: (x, y) for name, x, y in self.exported(self.shaping_font(), "\u0628\u05b0")}
        self.assertEqual(placed, {"beh": (0, 800), "sheva": (250, 900)})

    def test_glyph_export_refuses_what_it_cannot_order(self):
        font, cases = self.shaping_font(), {
            "T\u2066o\u2069": "isolates",                              # python-bidi does not know isolates
            "(" * 64 + "T": "63",                                       # past the 63 open brackets rule BD16 pairs
            "T\u2028o": "one line", "T\no": "one line",                  # line breaks, U+2028 included (class WS)
            "T\vo": "one line", "T\fo": "one line",                      # vertical tab and form feed break lines too
            "\u0628\u202e\u064e": "mark or control",                     # a mark cut off from its letter by U+202E
            "\u05d0\u200e\u05b0": "mark or control",                     # or by a direction mark
            "\u202b" * 31 + "\u202aTo": "nests direction controls",     # python-bidi stops at level 61, Unicode at 125
        }
        for text, words in cases.items():
            with self.subTest(text=text):
                reply = self.invoke("font.convert.glyphs-to-svg@1", font, {"text": text})
                self.assertIn(words, reply.get("error", {}).get("message", ""), reply)
        # a spacing mark too, such as a Devanagari vowel sign (category Mc), which would get a dotted circle
        devanagari = self.shaping_font(extra={0x0915: "ka", 0x093E: "sign-aa"})
        for text in ("\u0915\u202e\u093e", "\u0915\u202b\u093e\u202c"):
            with self.subTest(text=text):
                reply = self.invoke("font.convert.glyphs-to-svg@1", devanagari, {"text": text})
                self.assertIn("mark or control", reply.get("error", {}).get("message", ""), reply)

    def test_glyph_export_places_brackets_by_the_bracket_pair_rule(self):
        # the bracket-pair rule (UAX #9 N0), which python-bidi's older module lacks, gives both brackets of a pair one
        # direction; a bracket in a right-to-left run is drawn mirrored, "(" as parenright
        font, cases = self.shaping_font(), {
            "T (\u05d0\u05d1) \u05d0": [("T", 0), ("parenleft", 1200), ("bet-hebrew", 1800), ("alef-hebrew", 2400),
                                       ("parenright", 3000), ("alef-hebrew", 4200)],
            "\u06a9\u062a\u0627\u0628 (To) T": [("T", 0), ("parenleft", 1200), ("T", 1800), ("o", 2200),
                                              ("parenright", 2800), ("beh", 4000), ("alef.fina", 4600),
                                              ("teh.medi", 5200), ("kaf.init", 5800)],
            "\u202a\u05d0(\u05d0T\u05d0)\u0661": [("alef-hebrew", 0), ("parenleft", 600), ("alef-hebrew", 1200),
                                                ("T", 1800), ("alef-hebrew", 2400), ("parenright", 3000),
                                                ("one-arabic", 3600)],
            "T)\u05d0(\u05d0T\u0628)\u05d0": [("T", 0), ("parenright", 600), ("alef-hebrew", 1200), ("parenleft", 1800),
                                           ("alef-hebrew", 2400), ("T", 3000), ("beh", 3600), ("parenright", 4200),
                                           ("alef-hebrew", 4800)],
            # "(" under the override is a left-to-right letter, not a bracket (BD14), so ")" has no pair
            "\u202d2(\u202c\u202a\u0628\u0661 )\u05d0": [("two", 0), ("parenleft", 600), ("alef-hebrew", 1200),
                                                         ("parenleft", 1800), ("one-arabic", 3000), ("beh", 3600)],
        }
        for text, want in cases.items():
            with self.subTest(text=text):
                self.assertEqual([(name, x) for name, x, _ in self.exported(font, text)], want)
        # U+2E55 and U+2E56 (Unicode 14) pair like any brackets, though python-bidi's mirror table predates them
        newer = self.shaping_font(extra={0x2E55: "left-stroke", 0x2E56: "right-stroke"})
        self.assertEqual([(name, x) for name, x, _ in self.exported(newer, "T \u2e55\u05d0\u2e56 \u05d1")],
                         [("T", 0), ("left-stroke", 1200), ("alef-hebrew", 1800), ("right-stroke", 2400),
                          ("bet-hebrew", 3600)])
        # a mark after a bracket takes the bracket's direction, so it stays on its bracket
        self.assertEqual([name for name, _, _ in self.exported(font, "\u0661( \u0661)\u064e")],
                         ["parenleft", "fatha", "one-arabic", "parenright", "one-arabic"])

    def test_glyph_export_pairs_brackets_by_their_canonical_equivalents(self):
        # U+2329 is canonically U+3008, so U+2329 and U+3009 are a pair (UAX #9 BD16), here around text of the other
        # direction, which the bracket-pair rule decides; mirrored, U+3009 is drawn as U+3008 and U+2329 as U+232A
        font = self.shaping_font(extra={0x2329: "angle-left", 0x232A: "angle-right", 0x3008: "ideo-left",
                                        0x3009: "ideo-right"})
        self.assertEqual([(name, x) for name, x, _ in self.exported(font, "\u06a9\u062a\u0627\u0628 \u2329To\u3009 T")],
                         [("T", 0), ("ideo-left", 1200), ("T", 1800), ("o", 2200), ("angle-right", 2800), ("beh", 4000),
                          ("alef.fina", 4600), ("teh.medi", 5200), ("kaf.init", 5800)])

    def test_glyph_export_draws_brackets_that_take_the_direction_of_the_text_before_them(self):
        # the brackets hold only Hebrew, and Hebrew comes before them, so the bracket-pair rule (UAX #9 N0) sets them
        # right to left, where python-bidi's older module puts them too: drawn, mirrored, reading from the right
        self.assertEqual([(name, x) for name, x, _ in self.exported(self.shaping_font(), "T \u05d0(\u05d1)\u05d0")],
                         [("T", 0), ("alef-hebrew", 1200), ("parenleft", 1800), ("bet-hebrew", 2400),
                          ("parenright", 3000), ("alef-hebrew", 3600)])

    def test_glyph_export_refuses_a_bracket_the_font_cannot_mirror(self):
        reply = self.invoke("font.convert.glyphs-to-svg@1", self.shaping_font(without=(0x29,)), {"text": "\u0628("})
        self.assertIn("mirror", reply.get("error", {}).get("message", ""), reply)
        # with both brackets in the font the "(" of a right-to-left line is drawn mirrored, as ")"
        self.assertEqual([name for name, _, _ in self.exported(self.shaping_font(), "\u0628(")], ["parenright", "beh"])

    def test_glyph_export_mirrors_only_what_the_fonts_own_mirroring_covers(self):
        # the font has no ")", but its rtlm feature mirrors "(" itself, so "(" is drawn mirrored
        font = self.shaping_font(without=(0x29,), extra={0xE000: "parenleft-mirrored", 0x5B: "bracketleft"},
                                 features="feature rtlm { sub parenleft by parenleft-mirrored; } rtlm;")
        self.assertEqual([name for name, _, _ in self.exported(font, "\u0628(")], ["parenleft-mirrored", "beh"])
        # rtlm leaves "[" as it is and the font has no "]", so "[" would face the wrong way
        reply = self.invoke("font.convert.glyphs-to-svg@1", font, {"text": "\u0628["})
        self.assertIn("mirror", reply.get("error", {}).get("message", ""), reply)
        # an invisible mark before the bracket does not hide it from the check
        plain = self.shaping_font(without=(0x29,))
        reply = self.invoke("font.convert.glyphs-to-svg@1", plain, {"text": "\u0628\u200f("})
        self.assertIn("mirror", reply.get("error", {}).get("message", ""), reply)
        # U+221F mirrors to U+2BFE (Unicode 11), which python-bidi's table lacks and this font does not have
        angle = self.shaping_font(extra={0x221F: "right-angle"})
        reply = self.invoke("font.convert.glyphs-to-svg@1", angle, {"text": "\u05d0\u221f"})
        self.assertIn("mirror", reply.get("error", {}).get("message", ""), reply)

    def test_glyph_export_orders_code_points_newer_than_its_unicode_data(self):
        # U+10EC2 is a Unicode 16 Arabic letter: Python 3.12 does not know it, HarfBuzz does
        font = self.shaping_font(extra={0x10EC2: "dal-new"})
        self.assertEqual([name for name, _, _ in self.exported(font, "T \U00010ec2\u0628")], ["T", "beh", "dal-new"])
        # Garay digits (Unicode 16) are numbers to Unicode, not letters, so a Garay number keeps its order
        font = self.shaping_font(extra={0x10D41: "garay-one", 0x10D42: "garay-two"})
        self.assertEqual([name for name, _, _ in self.exported(font, "\u05d0 \U00010d41\U00010d42")],
                         ["garay-one", "garay-two", "alef-hebrew"])
        # an unassigned hidden code point stays hidden, and the line keeps its kerning
        self.assertEqual(self.exported(self.shaping_font(), "T\u2065o"), self.exported(self.shaping_font(), "To"))

    def test_glyph_export_orders_hebrew_a_symbol_font_maps_directly(self):
        # symbol fonts go through the bidi library too, so Hebrew they map directly still reads from the right
        font = self.icon_font([0x41, 0x05D0, 0x05D1], symbol=True)
        self.assertEqual([name for name, _, _ in self.exported(font, "\u05d0\u05d1")], ["icon5d1", "icon5d0"])

    def test_glyph_export_reads_the_widths_the_font_file_holds(self):
        self.assertEqual(self.exported(self.shaping_font(full_metrics=True), "To"), self.exported(self.shaping_font(), "To"))

    def test_glyph_export_reads_a_woff2_that_stores_its_widths_in_short_form(self):
        # WOFF2 may store hmtx in a short form of its own. fontTools 4.69.1 unpacks it into the short form of a font
        # file and leaves the count of widths in hhea as it was, so HarfBuzz would read the wrong widths
        path = self.shaping_font(full_metrics=True)
        packed = path[:-len("ttf")] + "woff2"
        with TTFont(path) as font:
            font.flavor = "woff2"
            font.flavorData = WOFF2FlavorData(transformedTables={"glyf", "loca", "hmtx"})
            font.save(packed)
        svgs = []
        for font in (path, packed):
            reply = self.invoke("font.convert.glyphs-to-svg@1", font, {"text": "To"})
            self.assertNotIn("error", reply, reply)
            with open(reply["result"]["outputs"]["vector"]["path"], encoding="utf-8") as f:
                svgs.append(f.read())
        self.assertEqual(svgs[0], svgs[1])

    def test_glyph_export_keeps_every_drawn_line_inside_the_picture(self):
        reply = self.invoke("font.convert.glyphs-to-svg@1", self.shaping_font(), {"text": "q"})
        self.assertEqual(reply["result"]["outputs"]["vector"]["props"]["viewBox"], "-100 0 700 1400", reply)

    def build(self, icons, settings=None, codes=None):
        path = os.path.join(tempfile.mkdtemp(dir=self.tmp), "icons.zip")
        with zipfile.ZipFile(path, "w") as archive:
            for name, svg in icons.items():
                archive.writestr(name, svg)
        inputs = {"icons": {"path": path, "format": "zip"}}
        if codes is not None:
            inputs["codes"] = {"path": os.path.join(self.tmp, "codes.json"), "format": "json"}
            with open(inputs["codes"]["path"], "w", encoding="utf-8") as file:
                json.dump(codes, file)
        return self.call({"method": "invoke", "params": {
            "capability": "vector.convert.icon-font@1", "settings": settings or {}, "inputs": inputs,
            "output_dir": tempfile.mkdtemp(dir=self.tmp)}})[0]

    def files(self, icons, settings=None, codes=None):
        response = self.build(icons, settings, codes)
        self.assertIn("result", response, response)
        output = response["result"]["outputs"]["archive"]
        with zipfile.ZipFile(output["path"]) as archive:
            return {name: archive.read(name) for name in archive.namelist()}, output["props"]

    def error(self, icons, **more):
        return self.build(icons, **more)["error"]["message"]

    def ink(self, svg, settings=None):
        """(covered area, bounds, advance) of one icon, in shares of the font's height."""
        files, _ = self.files({"x.svg": svg}, settings)
        with TTFont(io.BytesIO(files["icons.ttf"])) as font:
            name, glyphs, em = font.getBestCmap()[0xE000], font.getGlyphSet(), font["head"].unitsPerEm
            area, bounds = AreaPen(glyphs), BoundsPen(glyphs)
            glyphs[name].draw(area)
            glyphs[name].draw(bounds)
            # TrueType wants outer edges clockwise, which counts as a negative area.
            return -area.value / em ** 2, tuple(round(v / em, 3) for v in bounds.bounds), glyphs[name].width / em

    def test_icon_font_holds_every_icon_with_its_name_and_code(self):
        files, props = self.files({"Arrow Left.svg": SQUARE, "home.svg": SQUARE, "__MACOSX/._home.svg": "x",
                                   "notes.txt": "x", "\u062e\u0627\u0646\u0647.svg": SQUARE}, {"name": "My Icons", "prefix": "ui"})
        self.assertEqual(list(files), ["my-icons.woff2", "my-icons.ttf", "my-icons.css", "icons.json", "preview.html"])
        self.assertEqual(props["icons"], 3)
        listing = json.loads(files["icons.json"])["icons"]
        self.assertEqual(listing, {"arrow-left": "e000", "home": "e001", "\u062e\u0627\u0646\u0647": "e002"})
        css = files["my-icons.css"].decode()
        self.assertIn('.ui-home::before { content: "\\e001"; }', css)
        self.assertIn('font-family: "My Icons"', css)
        for name in ("my-icons.woff2", "my-icons.ttf"):
            with TTFont(io.BytesIO(files[name])) as font:
                self.assertLessEqual({0xE000, 0xE001, 0xE002}, set(font.getBestCmap()))
                self.assertEqual(font["name"].getDebugName(1), "My Icons")

    def test_icons_keep_their_place_and_size_unless_trimmed(self):
        area, bounds, advance = self.ink(SQUARE)
        self.assertAlmostEqual(area, 0.25, places=3)
        self.assertEqual((bounds, advance), ((0.25, 0.25, 0.75, 0.75), 1))
        area, bounds, advance = self.ink(SVG.format('<path d="M2 2h4v2H2z"/>'), {"trim": True})
        self.assertEqual((bounds, advance), ((0, 0.25, 1, 0.75), 1))
        wide = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 24"><path d="M0 0h48v12H0z"/></svg>'
        self.assertEqual(self.ink(wide)[1:], ((0, 0.5, 2, 1), 2))       # the top of the drawing is the top of the glyph

    def test_strokes_holes_clips_and_masks_are_kept(self):
        cases = {
            "stroke": ('<path d="M4 12h16" stroke="#000" stroke-width="3"/>', 48),
            "even-odd hole": ('<path fill-rule="evenodd" d="M2 2h20v20H2zM6 6h12v12H6z"/>', 256),
            "stroked box": ('<path d="M4 4h16v16H4z" fill="none" stroke="#000" stroke-width="2"/>', 128),
            "overlap": ('<path d="M2 2h12v12H2z"/><path d="M8 8h12v12H8z"/>', 252),
            "clip": ('<clipPath id="c"><path d="M0 0h12v24H0z"/></clipPath><path clip-path="url(#c)" d="M4 4h16v16H4z"/>', 128),
            "mask": ('<mask id="m"><path d="M0 0h24v24H0z" fill="#fff"/><path d="M8 8h8v8H8z"/></mask>'
                     '<path mask="url(#m)" d="M4 4h16v16H4z"/>', 192),
            "outside the canvas": ('<path d="M12 0h24v24H12z"/>', 288),
        }
        for name, (shapes, expected) in cases.items():
            with self.subTest(name):
                self.assertAlmostEqual(self.ink(SVG.format(shapes))[0] * 576, expected, delta=0.5)

    def test_drawings_that_skia_combines_wrongly_come_out_whole(self):
        # An envelope from Tabler Icons (MIT): in its own position the result loses part of the line.
        envelope = ('<g fill="none" stroke="#000" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
                    '<path d="M12 19h-7a2 2 0 0 1 -2 -2v-10a2 2 0 0 1 2 -2h14a2 2 0 0 1 2 2v8"/><path d="M16 19h6"/><path d="M3 7l9 6l9 -6"/></g>')
        plain = self.ink(SVG.format(envelope))[0]
        turned = self.ink(SVG.format('<g transform="rotate(90 12 12)">' + envelope + "</g>"))[0]
        self.assertAlmostEqual(plain, turned, places=3)
        self.assertGreater(plain, 0.15)

    def test_white_on_a_colour_becomes_a_hole(self):
        badge = '<path d="M2 2h20v20H2z" fill="{}"/><path d="M8 8h8v8H8z" fill="{}"/>'
        self.assertAlmostEqual(self.ink(SVG.format(badge.format("#0a5", "#fff")))[0] * 576, 336, delta=0.5)
        self.assertAlmostEqual(self.ink(SVG.format(badge.format("#fff", "#fff")))[0] * 576, 400, delta=0.5)
        self.assertAlmostEqual(self.ink(SVG.format(badge.format("#fff", "#0a5")))[0] * 576, 64, delta=0.5)

    def test_what_one_colour_cannot_show_is_reported(self):
        _, props = self.files({
            "flag.svg": SVG.format('<path d="M0 0h24v12H0z" fill="#c00"/><path d="M0 12h24v12H0z" fill="#00c"/>'),
            "soft.svg": SVG.format('<path d="M0 0h24v24H0z" opacity="0.2"/><path d="M6 6h4v4H6z"/>'), "plain.svg": SQUARE})
        self.assertEqual(props["warnings"], ["Faint shapes were left out: soft", "Several colours became one: flag"])

    def test_codes_stay_when_icons_come_and_go(self):
        first, _ = self.files({"home.svg": SQUARE, "star.svg": SQUARE})
        second, _ = self.files({"alarm.svg": SQUARE, "star.svg": SQUARE}, codes=json.loads(first["icons.json"]))
        listing = json.loads(second["icons.json"])
        self.assertEqual(listing["icons"], {"alarm": "e002", "star": "e001"})
        self.assertEqual(listing["retired"], {"home": "e000"})
        third, _ = self.files({"home.svg": SQUARE, "new.svg": SQUARE}, codes=listing)
        self.assertEqual(json.loads(third["icons.json"])["icons"], {"home": "e000", "new": "e003"})
        for codes, message in (([1], "icons.json"), ({"icons": {"a": "e000", "b": "e000"}}, "same code"),
                               ({"icons": {"a": "41"}}, "between")):
            with self.subTest(codes=codes):
                self.assertIn(message, self.error({"home.svg": SQUARE}, codes=codes))

    def test_typing_a_name_gives_the_icon(self):
        icons = {"arrow.svg": SQUARE, "arrow-left.svg": SQUARE, "\u062e\u0627\u0646\u0647.svg": SQUARE}
        files, _ = self.files(icons)
        with TTFont(io.BytesIO(files["icons.ttf"])) as font:
            rules = {}
            for lookup in font["GSUB"].table.LookupList.Lookup:
                for table in lookup.SubTable:
                    for first, ligatures in getattr(table, "ExtSubTable", table).ligatures.items():
                        rules.update({(first, *lig.Component): lig.LigGlyph for lig in ligatures})
            self.assertEqual(rules, {tuple("arrow"): "uniE000", (*"arrow", "hyphen", *"left"): "uniE001"})
        files, _ = self.files(icons, {"ligatures": False})
        with TTFont(io.BytesIO(files["icons.ttf"])) as font:
            self.assertNotIn("GSUB", font)
            self.assertNotIn(ord("a"), font.getBestCmap())

    def test_same_filename_in_a_new_folder_does_not_renumber_icons(self):
        files, _ = self.files({"solid/home.svg": SQUARE})
        first = json.loads(files["icons.json"])
        both, _ = self.files({"solid/home.svg": SQUARE, "outline/home.svg": SQUARE}, codes=first)
        current = json.loads(both["icons.json"])
        self.assertEqual(current["icons"], {"home": "e000", "outline-home": "e001"})
        last, _ = self.files({"outline/home.svg": SQUARE}, codes=current)
        self.assertEqual(json.loads(last["icons.json"])["icons"], {"outline-home": "e001"})

    def test_new_root_icon_cannot_take_a_previous_code(self):
        files, _ = self.files({"solid/home.svg": SQUARE})
        codes = json.loads(files["icons.json"])
        self.assertIn("Rename one", self.error({"solid/home.svg": SQUARE, "home.svg": SQUARE}, codes=codes))
        codes["paths"] = {"solid/home.svg": "missing"}
        self.assertIn("icons.json", self.error({"home.svg": SQUARE}, codes=codes))

    def test_icons_with_one_name_are_told_apart_by_folder(self):
        files, _ = self.files({"set/solid/home.svg": SQUARE, "set/outline/home.svg": SQUARE, "set/solid/star.svg": SQUARE})
        self.assertEqual(list(json.loads(files["icons.json"])["icons"]), ["outline-home", "solid-home", "star"])
        self.assertIn("Rename one", self.error({"Home.svg": SQUARE, "home!.svg": SQUARE}))

    def test_drawings_saved_in_utf_16(self):
        # Its 24 units are 96 mm wide, so the border also shows whether the size of the page was understood.
        drawing = '<?xml version="1.0" encoding="{}"?>\n' + SQUARE.replace("<svg ", '<svg width="96mm" height="96mm" ')
        plain, damaged = drawing.format("UTF-8").encode(), drawing.format("UTF-16").encode("utf-16")[:-1]
        # PowerShell makes the first one: UTF-16 under a line that says UTF-8. An editor that saves UTF-16 again as UTF-8 makes the last one.
        others = [("\ufeff" + drawing.format(said)).encode(encoding)
                  for said, encoding in (("UTF-8", "utf-16-le"), ("UTF-16", "utf-16-be"), ("UTF-16", "utf-8"))]
        for capability in ("vector.path.offset", "vector.path.simplify", "vector.convert.icon-font"):
            requests, made = [], []
            for number, data in enumerate((plain, *others, damaged)):
                path = os.path.join(self.tmp, f"{number}.svg")
                with open(path, "wb") as f:
                    f.write(data)
                inputs = {"vector": {"path": path}}
                if capability == "vector.convert.icon-font":
                    inputs = {"icons": {"path": path + ".zip"}}
                    with zipfile.ZipFile(path + ".zip", "w") as archive:
                        archive.write(path, "box.svg")
                requests.append({"method": "invoke", "params": {"capability": capability + "@1", "settings": {}, "inputs": inputs,
                                                                "output_dir": tempfile.mkdtemp(dir=self.tmp)}})
            *replies, refused = self.call(*requests)
            with self.subTest(capability=capability):
                for reply in replies:
                    self.assertIn("result", reply, reply)
                    (out,) = reply["result"]["outputs"].values()
                    with open(out["path"], "rb") as f:
                        made.append(f.read())
                self.assertEqual(made, made[:1] * 4)
                self.assertIn("cannot be read as an SVG", refused["error"]["message"])

    def test_unusable_icons_are_named(self):
        message = self.error({"good.svg": SQUARE, "empty.svg": SVG.format(""), "broken.svg": "<svg"})
        self.assertIn("2 of 3", message)
        self.assertIn("empty shows nothing", message)
        self.assertIn("broken cannot be read", message)
        self.assertIn("no SVG files", self.error({"photo.png": "x"}))
        self.assertIn("prefix", self.error({"home.svg": SQUARE}, settings={"prefix": "1"}))

    def test_two_runs_give_the_same_bytes(self):
        icons = {"home.svg": SQUARE, "star.svg": SVG.format('<circle cx="12" cy="12" r="9"/>')}
        first = self.files(icons)[0]
        time.sleep(1.1)             # fonts hold the second they were made in
        self.assertEqual(first, self.files(icons)[0])


    def test_keeps_the_fonts_own_modified_date(self):
        # Saving stamped the current time into the font, so each run gave a different file.
        with TTFont(FONT) as font:
            modified = font["head"].modified
        for cap in ("font.convert.desktop@1", "font.convert.outlines@1", "font.convert.web@1",
                    "font.edit.rename@1", "font.instance.static@1", "font.subset.characters@1"):
            with self.subTest(cap=cap):
                out = self.invoke(cap)["result"]["outputs"]["font"]["path"]
                with TTFont(out) as font:
                    self.assertEqual(font["head"].modified, modified)

    def drawn(self, name, letters, grid=1000, curves="ttf", fea="", axes=None):
        """A small font: every character is a box as wide as the number given for it."""
        names = {char: f"g{ord(char):04X}" for char in letters}
        order = [".notdef", *names.values()]
        builder = FontBuilder(grid, isTTF=curves == "ttf")
        builder.setupGlyphOrder(order)
        builder.setupCharacterMap({ord(char): glyph for char, glyph in names.items()})
        widths = {".notdef": grid // 2, **{names[char]: width for char, width in letters.items()}}
        shapes = {}
        for glyph, width in widths.items():
            pen = TTGlyphPen(None) if curves == "ttf" else T2CharStringPen(width, None)
            pen.moveTo((0, 0))
            for point in ((0, grid // 2), (width, grid // 2), (width, 0)):
                pen.lineTo(point)
            pen.closePath()
            shapes[glyph] = pen.glyph() if curves == "ttf" else pen.getCharString()
        if curves == "ttf":
            builder.setupGlyf(shapes)
        else:
            builder.setupCFF("Boxes", {}, shapes, {})
        builder.setupHorizontalMetrics({glyph: (width, 0) for glyph, width in widths.items()})
        builder.setupHorizontalHeader(ascent=grid * 8 // 10, descent=-grid // 5)
        builder.setupOS2(sTypoAscender=grid * 8 // 10, usWinAscent=grid, usWinDescent=grid // 5)
        builder.setupNameTable({"familyName": name, "styleName": "Regular"})
        builder.setupPost()
        if fea:
            addOpenTypeFeaturesFromString(builder.font, fea)
        if axes:
            builder.setupFvar(axes, [])
        path = os.path.join(self.tmp, f"{name}.{curves}")
        builder.save(path)
        return path

    def combine(self, font, other, **settings):
        out_dir = tempfile.mkdtemp(dir=self.tmp)
        reply = self.call({"method": "invoke", "params": {
            "capability": "font.merge.combine@1", "settings": settings, "output_dir": out_dir,
            "inputs": {"font": {"path": font}, "other": {"path": other}}}})[0]
        return reply["result"]["outputs"]["font"] if "result" in reply else reply["error"]["message"]

    def widths(self, path):
        with TTFont(path) as font:
            return {chr(code): font["hmtx"][glyph][0] * 1000 / font["head"].unitsPerEm
                    for code, glyph in font.getBestCmap().items()}

    def test_combine_adds_only_what_the_main_font_lacks(self):
        latin = self.drawn("Latin", {"A": 600, "1": 500})
        urdu = self.drawn("Urdu", {"A": 111, "1": 222, "\u067e": 700, "\u06cc": 800})
        made = self.combine(latin, urdu)
        self.assertEqual(made["props"]["added_characters"], 2)
        self.assertEqual(self.widths(made["path"]), {"A": 600, "1": 500, "\u067e": 700, "\u06cc": 800})
        with TTFont(made["path"]) as font:
            self.assertEqual(font["name"].getDebugName(1), "Latin")

    def test_combine_joins_different_grids_and_curves(self):
        latin = self.drawn("Latin", {"A": 600})
        greek = self.drawn("Greek", {"\u03b1": 1024}, grid=2048, curves="otf")
        for scale, width in ((1, 500), (1.5, 750)):
            made = self.combine(latin, greek, scale=scale)
            self.assertAlmostEqual(self.widths(made["path"])["\u03b1"], width, delta=1)
            self.assertEqual(self.widths(made["path"])["A"], 600)
        widths = self.widths(self.combine(greek, latin)["path"])
        self.assertEqual({char: round(width) for char, width in widths.items()}, {"A": 600, "\u03b1": 500})

    def test_combine_keeps_joining_letters_of_both_scripts(self):
        latin = self.drawn("Latin", {"f": 300, "i": 200, "\ufb01": 450}, fea="feature liga { sub g0066 g0069 by gFB01; } liga;")
        arabic = self.drawn("Arabic", {"\u0628": 700, "\ufe91": 300}, fea="languagesystem arab dflt;\n"
                            "feature init { script arab; sub g0628 by gFE91; } init;")
        with TTFont(self.combine(latin, arabic)["path"]) as font:
            features = {record.FeatureTag for record in font["GSUB"].table.FeatureList.FeatureRecord}
            scripts = {record.ScriptTag for record in font["GSUB"].table.ScriptList.ScriptRecord}
        self.assertLessEqual({"liga", "init"}, features)
        self.assertIn("arab", scripts)

    @staticmethod
    def rules(font, tag, script, language=None):
        """The characters that each feature starts from, for text in this script and language."""
        table = font[tag].table
        script = next(r.Script for r in table.ScriptList.ScriptRecord if r.ScriptTag == script)
        system = next((r.LangSys for r in script.LangSysRecord if r.LangSysTag == language), script.DefaultLangSys)
        chars, found = {glyph: chr(code) for code, glyph in font.getBestCmap().items()}, {}
        for record in (table.FeatureList.FeatureRecord[i] for i in system.FeatureIndex):
            for lookup in (table.LookupList.Lookup[i] for i in record.Feature.LookupListIndex):
                for rule in lookup.SubTable:
                    glyphs = getattr(rule, "ligatures", None) or getattr(rule, "mapping", None) or rule.Coverage.glyphs
                    found.setdefault(record.FeatureTag, set()).update(chars[glyph] for glyph in glyphs)
        return found

    def test_combine_keeps_kerning_and_ligatures_in_every_script_and_language(self):
        fea = "languagesystem DFLT dflt; {} feature kern {{ pos g0041 g0054 -80; }} kern; feature liga {{ sub g0066 g0069 by gFB01; }} liga;"
        letters = {"A": 600, "T": 500, "f": 300, "i": 200, "\ufb01": 450}
        # The second font brings rules for Latin, or for Latin in Japanese text, that the first has none for.
        japanese = self.drawn("Japanese", {"\u4e00": 1000, "\u4e8c": 1000}, fea="languagesystem DFLT dflt; languagesystem latn dflt; "
                              "languagesystem latn JAN; languagesystem kana dflt; feature kern { pos g4E00 g4E8C -40; } kern; "
                              "feature liga { sub g4E00 g4E8C by g4E8C; } liga;")
        for own in ("", "languagesystem latn dflt;"):
            latin = self.drawn("Latin", letters, fea=fea.format(own))
            for order in ((latin, japanese), (japanese, latin)):
                with self.subTest(own=own, order=order), TTFont(self.combine(*order)["path"]) as font:
                    for script, language in (("DFLT", None), ("latn", None), ("latn", "JAN "), ("kana", None)):
                        self.assertEqual(self.rules(font, "GPOS", script, language)["kern"], {"A", "\u4e00"})
                        self.assertEqual(self.rules(font, "GSUB", script, language)["liga"], {"f", "\u4e00"})

    def test_combine_keeps_the_kerning_of_old_fonts(self):
        paths = []
        for name, pair in (("Latin", "AT"), ("Greek", "\u0391\u03a4")):
            paths.append(self.drawn(name, dict.fromkeys(pair, 600)))
            with TTFont(paths[-1]) as font:
                table = KernTable_format_0(apple=False)
                table.coverage, table.version, table.tupleIndex = 1, 0, None
                table.kernTable = {tuple(font.getBestCmap()[ord(char)] for char in pair): -80}
                font["kern"] = newTable("kern")
                font["kern"].version, font["kern"].kernTables = 0, [table]
                font.save(paths[-1])
        with TTFont(self.combine(*paths)["path"]) as font:
            self.assertNotIn("kern", font)
            self.assertEqual(self.rules(font, "GPOS", "DFLT")["kern"], {"A", "\u0391"})

    def test_combine_keeps_vertical_text(self):
        latin = self.drawn("Latin", {"A": 600})
        for curves in ("ttf", "otf"):
            japanese = self.drawn("Japanese", {"\u4e00": 1000}, curves=curves)
            with TTFont(japanese) as font:
                builder = FontBuilder(font=font)
                builder.setupVerticalMetrics(dict.fromkeys(font.getGlyphOrder(), (1000, 80)))
                builder.setupVerticalHeader(ascent=500, descent=-500)
                font.save(japanese)
            with self.subTest(curves=curves), TTFont(self.combine(latin, japanese)["path"]) as font:
                self.assertEqual(set(font["vmtx"].metrics), set(font.getGlyphOrder()))
                latin_glyph, japanese_glyph = (font.getBestCmap()[ord(char)] for char in "A\u4e00")
                self.assertEqual(font["vmtx"][latin_glyph][0], 1000)
                # Both boxes are 500 high. One hangs from the 580 its font gives it, the other from the usual 800.
                self.assertEqual(font["vmtx"][japanese_glyph], (1000, 80 if curves == "ttf" else 300))

    def test_combine_keeps_the_licences_of_both(self):
        paths = []
        for name in ("Latin", "Greek"):
            paths.append(self.drawn(name, {name[0] if name == "Latin" else "\u03b1": 500}))
            with TTFont(paths[-1]) as font:
                font["name"].setName(f"Licence of {name}", 13, 3, 1, 0x409)
                font.save(paths[-1])
        with TTFont(self.combine(*paths)["path"]) as font:
            self.assertEqual(font["name"].getDebugName(13), "Licence of Latin\nLicence of Greek")

    def test_combine_preserves_localized_rights_when_subsetting(self):
        latin = self.drawn("Latin", {"A": 500})
        greek = self.drawn("Greek", {"α": 500})
        for path, name in ((latin, "Latin"), (greek, "Greek")):
            with TTFont(path) as font:
                font["name"].setName(f"Licence of {name}", 13, 3, 1, 0x409)
                font["name"].setName(f"Licence de {name}", 13, 3, 1, 0x40C)
                if path == greek:
                    font["name"].setName("Άδεια", 13, 3, 1, 0x408)
                font.save(path)
        with TTFont(self.combine(latin, greek, unicodes="U+03B1")["path"]) as font:
            names = font["name"]
            self.assertEqual(str(names.getName(13, 3, 1, 0x409)), "Licence of Latin\nLicence of Greek")
            self.assertEqual(str(names.getName(13, 3, 1, 0x40C)), "Licence de Latin\nLicence de Greek")
            self.assertEqual(str(names.getName(13, 3, 1, 0x408)), "Άδεια")

    def test_combine_is_repeatable(self):
        latin = self.drawn("Latin", {"A": 600})
        greek = self.drawn("Greek", {"α": 500})
        for index, path in enumerate((latin, greek)):
            with TTFont(path, recalcTimestamp=False) as font:
                font["head"].created = 3700000000 + index
                font["head"].modified = 3800000000 + index
                font.save(path)
        for fmt in ("ttf", "woff", "woff2"):
            with self.subTest(fmt=fmt):
                paths = [self.combine(latin, greek, format=fmt)["path"] for _ in range(2)]
                with TTFont(paths[0]) as merged:
                    self.assertEqual(merged["head"].created, 3700000000)
                    self.assertEqual(merged["head"].modified, 3800000001)
                with open(paths[0], "rb") as first, open(paths[1], "rb") as second:
                    self.assertEqual(first.read(), second.read())

    def test_combine_limits_ranges_and_rejects_collections(self):
        latin = self.drawn("Latin", {"A": 600})
        greek = self.drawn("Greek", {"α": 500})
        for codes in ("U+10FFFF-110000", "U+06FF-0600"):
            self.assertIn("must look like", self.combine(latin, greek, unicodes=codes))
        mixed = self.combine(latin, greek, unicodes="U+0000-10FFFF")
        self.assertEqual(self.widths(mixed["path"]), {"A": 600, "α": 500})
        path = os.path.join(self.tmp, "pair.ttc")
        with TTCollection() as collection:
            collection.fonts = [TTFont(latin), TTFont(greek)]
            collection.save(path)
        self.assertIn("collection of 2 fonts", self.combine(latin, path))

    def test_combine_settings(self):
        latin = self.drawn("Latin", {"A": 600})
        mixed = self.drawn("Mixed", {"\u0628": 700, "\u03b1": 400})
        made = self.combine(latin, mixed, unicodes="U+0600-06FF", family="House Font", format="woff2")
        self.assertEqual(set(self.widths(made["path"])), {"A", "\u0628"})
        with TTFont(made["path"]) as font:
            self.assertEqual((font.flavor, font["name"].getDebugName(1)), ("woff2", "House Font"))

    def test_combine_says_why_it_cannot_work(self):
        latin = self.drawn("Latin", {"A": 600})
        self.assertIn("nothing to add", self.combine(latin, latin))
        self.assertIn("must look like", self.combine(latin, self.drawn("More", {"B": 5}), unicodes="arabic"))
        variable = self.drawn("Flex", {"B": 500}, axes=[("wght", 100, 400, 900, "Weight")])
        self.assertIn("font.instance.static", self.combine(latin, variable))



class KerningInspectionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="cw-font-kern-")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _build_font(self, name, chars, *, fea=None, legacy_kern=None, flavor=None):
        glyph_names = [".notdef"]
        cmap = {}
        for ch in chars:
            gname = ch if (ch.isascii() and ch.isalpha()) else f"g{ord(ch):04X}"
            if gname not in glyph_names:
                glyph_names.append(gname)
            cmap[ord(ch)] = gname

        fb = FontBuilder(1000, isTTF=True)
        fb.setupGlyphOrder(glyph_names)
        fb.setupCharacterMap(cmap)
        glyphs = {}
        for gname in glyph_names:
            pen = TTGlyphPen(None)
            if gname != ".notdef":
                pen.moveTo((50, 0))
                pen.lineTo((50, 700))
                pen.lineTo((550, 700))
                pen.lineTo((550, 0))
                pen.closePath()
            glyphs[gname] = pen.glyph()
        fb.setupGlyf(glyphs)
        fb.setupHorizontalMetrics({g: (600, 50) for g in glyph_names})
        fb.setupHorizontalHeader(ascent=800, descent=-200)
        fb.setupNameTable({"familyName": name, "styleName": "Regular"})
        fb.setupOS2()
        fb.setupPost()
        font = fb.font
        if fea:
            addOpenTypeFeaturesFromString(font, fea)
        if legacy_kern:
            kern_table = newTable("kern")
            kern_table.version = 0
            sub = KernTable_format_0()
            sub.format = 0
            sub.version = 0
            sub.coverage = 1
            sub.kernTable = dict(legacy_kern)
            kern_table.kernTables = [sub]
            font["kern"] = kern_table
        ext = flavor or "ttf"
        path = os.path.join(self.tmp, f"{name}.{ext}")
        font.flavor = flavor
        font.recalcTimestamp = False
        font.save(path)
        return path

    def _call(self, font_path, settings=None):
        out_dir = tempfile.mkdtemp(dir=self.tmp)
        req = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "invoke",
            "params": {
                "capability": "font.inspect.kerning@1",
                "inputs": {"font": {"path": font_path}},
                "settings": settings or {},
                "output_dir": out_dir,
            },
        }
        env = {**os.environ, "PYTHONUTF8": "1"}
        proc = subprocess.run(
            [sys.executable, "-I", "-X", "utf8", ADAPTER],
            input=json.dumps(req) + "\n",
            capture_output=True,
            text=True,
            encoding="utf-8",
            env=env,
            check=True,
        )
        return json.loads(proc.stdout.strip())

    def _run(self, font_path, settings=None):
        resp = self._call(font_path, settings)
        self.assertNotIn("error", resp, resp.get("error"))
        out = resp["result"]["outputs"]["kerning"]
        with open(out["path"], encoding="utf-8") as f:
            return json.load(f), out["props"], out["path"]

    def test_fixture_without_kerning_reports_cleanly_and_deterministically(self):
        report1, props1, path1 = self._run(FONT)
        report2, _, path2 = self._run(FONT)
        self.assertFalse(report1["has_kerning"])
        self.assertEqual(report1["effective_source"], "none")
        self.assertEqual(report1["summary"]["pair_count"], 0)
        self.assertEqual(props1["pair_count"], 0)
        self.assertTrue(any("no kerning" in w.lower() for w in report1["warnings"]))
        with open(path1, "rb") as f1, open(path2, "rb") as f2:
            self.assertEqual(f1.read(), f2.read())
        self.assertEqual(report1, report2)

    def test_gpos_format1_pairs_stats_script_coverage_and_latin_audit(self):
        fea = """
        languagesystem DFLT dflt;
        languagesystem latn dflt;
        languagesystem latn TRK;
        feature kern {
            pos A V -80;
            pos T o -60;
            pos W e -40;
            pos L T -70;
            pos V a -50;
            pos r v 25;
        } kern;
        """
        font_path = self._build_font("KernedSans", "AVToWeLVarv", fea=fea)
        report, props, _ = self._run(font_path)
        self.assertTrue(report["has_kerning"])
        self.assertEqual(report["effective_source"], "gpos")
        self.assertEqual(report["summary"]["pair_count"], 6)
        self.assertEqual(report["summary"]["negative_pair_count"], 5)
        self.assertEqual(report["summary"]["positive_pair_count"], 1)
        self.assertEqual(report["summary"]["min_adjustment"], -80)
        self.assertEqual(report["summary"]["max_adjustment"], 25)
        self.assertEqual(report["summary"]["min_em_percent"], -8.0)
        self.assertEqual(report["tightest_pairs"][0]["pair_text"], "AV")
        self.assertEqual(report["tightest_pairs"][0]["value"], -80)
        self.assertEqual(report["widest_pairs"][0]["pair_text"], "rv")
        self.assertEqual(report["widest_pairs"][0]["value"], 25)

        scripts = {s["script"]: s for s in report["tables"]["gpos"]["script_coverage"]}
        self.assertIn("latn", scripts)
        self.assertEqual(scripts["latn"]["languages"], ["TRK", "dflt"])
        self.assertEqual(scripts["latn"]["features"], ["kern"])

        audit_map = {p["pair"]: p for p in report["common_pair_audit"]["pairs"]}
        self.assertTrue(audit_map["AV"]["kerned"])
        self.assertEqual(audit_map["AV"]["value"], -80)
        self.assertTrue(audit_map["To"]["kerned"])
        self.assertFalse(audit_map["VA"]["kerned"])
        self.assertTrue(audit_map["VA"]["supported"])
        self.assertEqual(props["audit_kerned"], 6)

    def test_gpos_format2_class_kerning_and_exception_precedence(self):
        fea = """
        languagesystem DFLT dflt;
        languagesystem latn dflt;
        @leftA = [A g00C1];
        @rightVW = [V W];
        feature kern {
            pos A V -90;
            pos @leftA @rightVW -60;
        } kern;
        """
        font_path = self._build_font("ClassKern", "A\u00c1VW", fea=fea)
        report, _, _ = self._run(font_path, {"include_all_pairs": True})
        self.assertTrue(report["has_kerning"])
        self.assertEqual(report["summary"]["pair_count"], 4)
        self.assertGreater(report["tables"]["gpos"]["format2_subtables"], 0)
        self.assertGreater(report["tables"]["gpos"]["format2_class_pairs"], 0)
        by_pair = {(p["left_glyph"], p["right_glyph"]): p["value"] for p in report["pairs"]}
        self.assertEqual(by_pair[("A", "V")], -90)
        self.assertEqual(by_pair[("A", "W")], -60)
        self.assertEqual(by_pair[("g00C1", "V")], -60)
        self.assertEqual(by_pair[("g00C1", "W")], -60)

    def test_legacy_kern_table_fallback_and_warning(self):
        font_path = self._build_font(
            "LegacyKern",
            "AVToox",
            legacy_kern={("A", "V"): -75, ("T", "o"): -45, ("o", "x"): 15},
        )
        report, props, _ = self._run(font_path)
        self.assertTrue(report["has_kerning"])
        self.assertEqual(report["effective_source"], "kern")
        self.assertEqual(report["summary"]["pair_count"], 3)
        self.assertEqual(props["legacy_kern_pair_count"], 3)
        self.assertEqual(props["gpos_pair_count"], 0)
        self.assertTrue(any("legacy kern" in w.lower() for w in report["warnings"]))

    def test_gpos_and_legacy_kern_mismatch_warning(self):
        fea = """
        languagesystem DFLT dflt;
        feature kern {
            pos A V -80;
            pos T o -55;
        } kern;
        """
        font_path = self._build_font(
            "DualKern",
            "AVTo",
            fea=fea,
            legacy_kern={("A", "V"): -70},
        )
        report, _, _ = self._run(font_path)
        self.assertEqual(report["effective_source"], "gpos")
        self.assertEqual(report["summary"]["pair_count"], 2)
        self.assertEqual(report["tightest_pairs"][0]["value"], -80)
        self.assertTrue(any("different pair counts" in w.lower() for w in report["warnings"]))

    def test_script_filter_and_vertical_kerning(self):
        fea = """
        languagesystem DFLT dflt;
        languagesystem latn dflt;
        languagesystem cyrl dflt;
        lookup latn_kern {
            pos A V -50;
        } latn_kern;
        lookup cyrl_kern {
            pos g0410 g0412 -35;
        } cyrl_kern;
        feature kern {
            script latn;
            lookup latn_kern;
            script cyrl;
            lookup cyrl_kern;
        } kern;
        feature vkrn {
            pos A <0 0 0 -110> V <0 0 0 0>;
        } vkrn;
        """
        font_path = self._build_font("MultiScript", "AV\u0410\u0412", fea=fea)
        latn_rep, _, _ = self._run(font_path, {"script": "latn"})
        self.assertEqual(latn_rep["summary"]["pair_count"], 1)
        self.assertEqual(latn_rep["tightest_pairs"][0]["pair_text"], "AV")

        missing_rep, _, _ = self._run(font_path, {"script": "arab"})
        self.assertFalse(missing_rep["has_kerning"])
        self.assertFalse(missing_rep["tables"]["gpos"]["script_matched"])
        self.assertTrue(any("arab" in w for w in missing_rep["warnings"]))

        vert_rep, _, _ = self._run(font_path, {"direction": "vertical"})
        self.assertTrue(vert_rep["has_kerning"])
        self.assertEqual(vert_rep["summary"]["pair_count"], 1)
        self.assertEqual(vert_rep["tightest_pairs"][0]["value"], -110)

    def test_custom_audit_pairs_top_pairs_and_woff2(self):
        fea = """
        languagesystem DFLT dflt;
        feature kern {
            pos A V -85;
            pos T o -45;
            pos W e -30;
        } kern;
        """
        font_path = self._build_font("WebKern", "AVToWe", fea=fea, flavor="woff2")
        report, _, _ = self._run(font_path, {"audit_pairs": "AV, To, ZQ", "top_pairs": 1})
        self.assertEqual(report["font"]["flavor"], "woff2")
        self.assertEqual(len(report["tightest_pairs"]), 1)
        self.assertEqual(report["tightest_pairs"][0]["pair_text"], "AV")
        audit = report["common_pair_audit"]
        self.assertEqual(audit["summary"]["checked"], 3)
        self.assertEqual(audit["summary"]["supported"], 2)
        self.assertEqual(audit["summary"]["kerned"], 2)
        self.assertEqual(audit["summary"]["missing_glyphs"], 1)
        self.assertEqual(audit["summary"]["coverage_percent"], 100.0)

    @staticmethod
    def _pairs_with_direction(report, field="pairs"):
        return [
            (p["left_glyph"], p["right_glyph"], p["direction"], p["value"])
            for p in report[field]
        ]

    def test_opposing_horizontal_and_vertical_adjustments_remain_separate(self):
        fea = """
        languagesystem DFLT dflt;
        feature kern {
            lookup horizontal_first {
                pos A V -60;
            } horizontal_first;
            lookup horizontal_second {
                pos A V -20;
            } horizontal_second;
        } kern;
        feature vkrn {
            lookup vertical_first {
                pos A <0 0 0 50> V <0 0 0 0>;
            } vertical_first;
            lookup vertical_second {
                pos A <0 0 0 30> V <0 0 0 0>;
            } vertical_second;
        } vkrn;
        """
        gpos_path = self._build_font("OpposingGpos", "AV", fea=fea)

        legacy_path = self._build_font("OpposingLegacy", "AV", legacy_kern={("A", "V"): -60})
        with TTFont(legacy_path) as font:
            subs = []
            for coverage, value in ((1, -60), (0, 50), (1, -20), (0, 30)):
                sub = KernTable_format_0()
                sub.format = 0
                sub.version = 0
                sub.coverage = coverage
                sub.kernTable = {("A", "V"): value}
                subs.append(sub)
            font["kern"].kernTables = subs
            font.recalcTimestamp = False
            font.save(legacy_path)

        for path, source in ((gpos_path, "gpos"), (legacy_path, "kern")):
            with self.subTest(source=source):
                report, props, _ = self._run(path, {
                    "direction": "both", "include_all_pairs": True, "audit_pairs": "AV,ZQ",
                })
                self.assertTrue(report["has_kerning"])
                self.assertEqual(report["effective_source"], source)
                self.assertEqual(self._pairs_with_direction(report), [
                    ("A", "V", "horizontal", -80),
                    ("A", "V", "vertical", 80),
                ])
                self.assertEqual(self._pairs_with_direction(report, "tightest_pairs"), [
                    ("A", "V", "horizontal", -80),
                ])
                self.assertEqual(self._pairs_with_direction(report, "widest_pairs"), [
                    ("A", "V", "vertical", 80),
                ])
                self.assertEqual([p["em_percent"] for p in report["pairs"]], [-8.0, 8.0])
                table = report["tables"]["gpos" if source == "gpos" else "legacy_kern"]
                self.assertEqual(table["pair_count"], 2)
                self.assertEqual(props["pair_count"], 2)
                summary = report["summary"]
                self.assertEqual(summary["pair_count"], 2)
                self.assertEqual(summary["negative_pair_count"], 1)
                self.assertEqual(summary["positive_pair_count"], 1)
                self.assertEqual(summary["mean_abs_adjustment"], 80.0)
                horizontal = report["summary_by_direction"]["horizontal"]
                vertical = report["summary_by_direction"]["vertical"]
                self.assertEqual(horizontal["pair_count"], 1)
                self.assertEqual(horizontal["mean_adjustment"], -80.0)
                self.assertEqual(vertical["pair_count"], 1)
                self.assertEqual(vertical["mean_adjustment"], 80.0)
                audit = report["common_pair_audit"]
                self.assertEqual(
                    [(p["pair"], p["direction"], p["supported"], p["kerned"], p["value"]) for p in audit["pairs"]],
                    [
                        ("AV", "horizontal", True, True, -80),
                        ("AV", "vertical", True, True, 80),
                        ("ZQ", "horizontal", False, False, 0),
                        ("ZQ", "vertical", False, False, 0),
                    ],
                )
                self.assertEqual(audit["summary"]["checked"], 2)
                self.assertEqual(audit["summary"]["supported"], 1)
                self.assertEqual(audit["summary"]["kerned"], 1)

                for direction, value in (("horizontal", -80), ("vertical", 80)):
                    single, _, _ = self._run(path, {"direction": direction, "include_all_pairs": True})
                    self.assertEqual(self._pairs_with_direction(single), [("A", "V", direction, value)])
                    self.assertEqual(list(single["summary_by_direction"]), [direction])

    def test_zero_specific_pair_overrides_later_class_adjustment(self):
        fea = """
        languagesystem DFLT dflt;
        @leftA = [A B];
        @rightVW = [V W];
        feature kern {
            pos A V 0;
            pos @leftA @rightVW -60;
        } kern;
        """
        for direction in ("horizontal", "vertical"):
            for extension in (False, True):
                with self.subTest(direction=direction, extension=extension):
                    path = self._build_font("ZeroException", "ABVW", fea=fea)
                    with TTFont(path) as font:
                        gpos = font["GPOS"].table
                        lookup = gpos.LookupList.Lookup[0]
                        self.assertEqual(len(gpos.LookupList.Lookup), 1)
                        self.assertEqual([st.Format for st in lookup.SubTable], [1, 2])
                        if direction == "vertical":
                            gpos.FeatureList.FeatureRecord[0].FeatureTag = "vkrn"
                            for st in lookup.SubTable:
                                if st.Format == 1:
                                    records = [r for ps in st.PairSet for r in ps.PairValueRecord]
                                else:
                                    records = [r for c1 in st.Class1Record for r in c1.Class2Record]
                                converted = {}
                                for record in records:
                                    if record.Value1 is not None:
                                        identity = id(record.Value1)
                                        if identity not in converted:
                                            value = otTables.ValueRecord()
                                            value.YAdvance = getattr(record.Value1, "XAdvance", 0)
                                            converted[identity] = value
                                        record.Value1 = converted[identity]
                                st.ValueFormat1 = 8
                        if extension:
                            wrapped = []
                            for st in lookup.SubTable:
                                ext = otTables.ExtensionPos()
                                ext.Format = 1
                                ext.ExtensionLookupType = 2
                                ext.ExtSubTable = st
                                wrapped.append(ext)
                            lookup.LookupType = 9
                            lookup.SubTable = wrapped
                            lookup.SubTableCount = len(wrapped)
                        font.recalcTimestamp = False
                        font.save(path)

                    report, _, _ = self._run(path, {
                        "direction": "both", "include_all_pairs": True, "audit_pairs": "AV,AW",
                    })
                    self.assertEqual(
                        [(p["left_glyph"], p["right_glyph"], p["value"]) for p in report["pairs"]],
                        [("A", "W", -60), ("B", "V", -60), ("B", "W", -60)],
                    )
                    self.assertEqual(self._pairs_with_direction(report), [
                        ("A", "W", direction, -60),
                        ("B", "V", direction, -60),
                        ("B", "W", direction, -60),
                    ])
                    audit = report["common_pair_audit"]["pairs"]
                    self.assertEqual(
                        [(p["direction"], p["kerned"], p["value"]) for p in audit[:2]],
                        [("horizontal", False, 0), ("vertical", False, 0)],
                    )

    def test_first_match_precedence_within_and_across_subtables(self):
        fea = """
        languagesystem DFLT dflt;
        @leftA = [A B];
        @rightVW = [V W];
        feature kern {
            lookup exceptions {
                pos A V -10;
                pos A W -11;
                pos @leftA @rightVW -60;
            } exceptions;
            lookup additional {
                pos A V -5;
            } additional;
        } kern;
        """
        path = self._build_font("Precedence", "ABVWY", fea=fea)
        with TTFont(path) as font:
            lookups = font["GPOS"].table.LookupList.Lookup
            self.assertEqual(len(lookups), 2)
            first = lookups[0]
            specific = next(st for st in first.SubTable if st.Format == 1)
            classes = next(st for st in first.SubTable if st.Format == 2)

            # Within one subtable, the first A/V record is zero; a later duplicate loses.
            records = specific.PairSet[0].PairValueRecord
            records.sort(key=lambda r: r.SecondGlyph)
            records[0].Value1.XAdvance = 0
            duplicate = copy.deepcopy(records[0])
            duplicate.Value1.XAdvance = -99
            records.insert(1, duplicate)
            specific.PairSet[0].PairValueCount = len(records)

            # An earlier class subtable matches every valid second glyph of B.
            # Its default class is zero, so a later specific B/Y adjustment must not apply.
            later = copy.deepcopy(specific)
            later.Coverage.glyphs = ["B"]
            later.PairSet = [copy.deepcopy(specific.PairSet[0])]
            by = copy.deepcopy(records[0])
            by.SecondGlyph = "Y"
            by.Value1.XAdvance = -30
            later.PairSet[0].PairValueRecord = [by]
            later.PairSet[0].PairValueCount = 1
            first.SubTable = [specific, classes, later]
            first.SubTableCount = 3
            font.recalcTimestamp = False
            font.save(path)

        report, _, _ = self._run(path, {"include_all_pairs": True, "audit_pairs": "AV,BY"})
        # The separate additional lookup still applies its own -5 to A/V.
        self.assertEqual(self._pairs_with_direction(report), [
            ("A", "V", "horizontal", -5),
            ("A", "W", "horizontal", -11),
            ("B", "V", "horizontal", -60),
            ("B", "W", "horizontal", -60),
        ])

    def test_invalid_settings_report_clear_errors(self):
        for bad_settings, expected in (
            ({"audit_pairs": "ABC"}, "two-character"),
            ({"script": "latin_long"}, "1-4 character"),
            ({"direction": "diagonal"}, "horizontal, vertical, or both"),
            ({"top_pairs": -1}, "between 0 and 500"),
        ):
            with self.subTest(bad_settings=bad_settings):
                resp = self._call(FONT, bad_settings)
                self.assertIn("error", resp)
                self.assertIn(expected, resp["error"]["message"])


class WebRangeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def font(self, codes, family="Test Sans", weight=400, embed=0, italic=False, width=5):
        path = os.path.join(self.tmp, "font.ttf")
        names = [".notdef", *(f"u{code:X}" for code in codes)]
        pen = TTGlyphPen(None)
        pen.moveTo((0, 0))
        pen.lineTo((400, 0))
        pen.lineTo((400, 500))
        pen.closePath()
        glyph, builder = pen.glyph(), FontBuilder(1000)
        builder.setupGlyphOrder(names)
        builder.setupCharacterMap(dict(zip(codes, names[1:])))
        builder.setupGlyf({name: glyph for name in names})
        builder.setupHorizontalMetrics({name: (600, 0) for name in names})
        builder.setupHorizontalHeader(ascent=800, descent=-200)
        builder.setupNameTable({"familyName": family, "styleName": "Regular"})
        builder.setupOS2(usWeightClass=weight, usWidthClass=width, fsType=embed, fsSelection=1 if italic else 64)
        builder.setupPost()
        builder.save(path)
        return path

    def split(self, path, **settings):
        line = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
            "capability": "font.subset.web-ranges@1", "settings": settings, "inputs": {"font": {"path": path}},
            "output_dir": tempfile.mkdtemp(dir=self.tmp)}}) + "\n"
        reply = json.loads(subprocess.run([sys.executable, "-I", "-X", "utf8", ADAPTER], input=line, capture_output=True,
                                          text=True, encoding="utf-8").stdout)
        if "error" in reply:
            return reply["error"]["message"], None
        with zipfile.ZipFile(reply["result"]["outputs"]["archive"]["path"]) as archive:
            files = {name: archive.read(name) for name in archive.namelist()}
        css = files["fonts.css"].decode()
        rules = {}
        for name, body in re.findall(r"/\* (\S+) \*/\n@font-face \{(.*?)\n\}", css, re.S):
            rules[name] = dict(re.findall(r"^  ([\w-]+): (.*);$", body, re.M))
        return files, rules

    @staticmethod
    def codes(text):
        found = set()
        for part in text.split(", "):
            first, _, last = part[2:].partition("-")
            found |= set(range(int(first, 16), int(last or first, 16) + 1))
        return found

    def test_every_character_is_in_exactly_one_part(self):
        codes = [*range(0x20, 0x7F), 0xE9, 0x11F, 0x1EA1, 0x3B1, 0x1F00, 0x416, 0x4D8, 0x5D0, 0x627, 0x905, 0xE01, 0x2200, 0x2605, 0x1680]
        files, rules = self.split(self.font(codes))
        self.assertEqual(set(rules), {"latin", "vietnamese", "latin-ext", "greek", "greek-ext", "cyrillic", "cyrillic-ext", "hebrew",
                                      "arabic", "devanagari", "thai", "math", "symbols", "other"})
        seen = [code for rule in rules.values() for code in self.codes(rule["unicode-range"])]
        self.assertEqual(sorted(seen), sorted(codes))
        for name, rule in rules.items():
            file = re.search(r'url\("(.*?)"\)', rule["src"])[1]
            with self.subTest(part=name), TTFont(io.BytesIO(files[file])) as part:
                wanted = self.codes(rule["unicode-range"])
                self.assertLessEqual(wanted, set(part.getBestCmap()))
                self.assertLessEqual(set(part.getBestCmap()) - wanted, {0x20, 0x25CC, 0x200C, 0x200D})
                self.assertEqual(part.flavor, "woff2")
        self.assertEqual(files["fonts.css"].decode().rindex("/*"), files["fonts.css"].decode().index("/* latin */"))      # last, as it wins

    def test_the_style_sheet_describes_the_font(self):
        files, rules = self.split(self.font([65, 66], 'My "Best" Font', 700, italic=True), url="/fonts", display="optional")
        rule = rules["latin"]
        self.assertEqual((rule["font-family"], rule["font-weight"], rule["font-style"], rule["font-display"]),
                         ('"My \\22 Best\\22  Font"', "700", "italic", "optional"))
        self.assertEqual(rule["src"], 'url("/fonts/my-best-font-700-italic-latin.woff2") format("woff2")')
        self.assertIn('url("my-best-font-700-italic-latin.woff2")', files["preview.html"].decode())       # opens from the folder
        self.assertEqual(rule["unicode-range"], "U+41-42")
        self.assertEqual(self.split(self.font([65]), family="Brand")[1]["latin"]["font-family"], '"Brand"')

    def test_narrow_and_wide_fonts_say_so(self):
        for width, wanted in ((1, "50%"), (3, "75%"), (4, "87.5%"), (5, None), (7, "125%"), (9, "200%")):
            with self.subTest(width=width):
                self.assertEqual(self.split(self.font([65], width=width))[1]["latin"].get("font-stretch"), wanted)

    def test_what_the_maker_forbids_is_not_done(self):
        for bits, words in ((0x0100, "may not be cut into parts"), (0x0108, "may not be cut into parts"), (0x0200, "only its bitmaps"),
                            (0x0204, "only its bitmaps"), (0x0002, "may not be embedded")):
            with self.subTest(bits=hex(bits)):
                self.assertIn(words, self.split(self.font([65], embed=bits))[0])
        for bits in (0, 0x0004, 0x0008):
            self.assertIsNotNone(self.split(self.font([65], embed=bits))[1])

    def test_a_family_name_cannot_leave_the_style_sheet(self):
        name = 'A</style><script>alert("1")</script>&\\ é'
        for files, rules in (self.split(self.font([65]), family=name), self.split(self.font([65], name))):
            page, css = files["preview.html"].decode(), files["fonts.css"].decode()
            self.assertEqual((page.count("</style>"), page.count("<script"), css.count("<")), (1, 0, 0))
            written = rules["latin"]["font-family"]
            self.assertEqual(re.sub(r"\\([0-9a-f]+) ", lambda m: chr(int(m[1], 16)), written[1:-1]), name)
            self.assertIn(f"font:24px {written},serif", page)

    def test_large_alphabets_come_in_pieces_and_parts_can_be_chosen(self):
        path = self.font([65, 0x3B1, *range(0x4E00, 0x4E00 + 500)])
        _, rules = self.split(path)
        self.assertEqual(sorted(rules), ["east-asian-01", "east-asian-02", "east-asian-03", "greek", "latin"])
        self.assertEqual(sorted(self.split(path, keep="Latin, greek")[1]), ["greek", "latin"])
        self.assertEqual(len(self.split(path, keep="east-asian")[1]), 3)
        self.assertIn("no part named thai. It has: east-asian, greek, latin", self.split(path, keep="latin,thai")[0])

    def test_a_real_font_gets_smaller_and_a_forbidden_one_is_refused(self):
        files, rules = self.split(FONT)
        listed = json.loads(files["parts.json"])["parts"]
        self.assertEqual({row["part"] for row in listed}, set(rules))
        self.assertTrue(all(row["bytes"] == len(files[row["file"]]) for row in listed))
        self.assertIn("may not be embedded", self.split(self.font([65], embed=2))[0])
        self.assertIsNotNone(self.split(self.font([65], embed=8))[1])


class FontCompareTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def font(self, name, widths, em=1000, shift=0, ascent=0.8, kern=False, version="1.0", rules=""):
        """A font of plain blocks, given as character: width in shares of the em."""
        path, builder = os.path.join(self.tmp, name), FontBuilder(em)
        glyphs = {".notdef": 0.5, **{f"u{ord(char):X}": width for char, width in widths.items()}}
        builder.setupGlyphOrder(list(glyphs))
        builder.setupCharacterMap({ord(char): f"u{ord(char):X}" for char in widths})
        drawn = {}
        for glyph, width in glyphs.items():
            pen = TTGlyphPen(None)
            for i, (x, y) in enumerate(((0.05, 0), (width - 0.05, 0), (width - 0.05, 0.5 + (shift if glyph == "u42" else 0)))):
                (pen.lineTo if i else pen.moveTo)((round(x * em), round(y * em)))
            pen.closePath()
            drawn[glyph] = pen.glyph()
        builder.setupGlyf(drawn)
        builder.setupHorizontalMetrics({glyph: (round(width * em), round(0.05 * em)) for glyph, width in glyphs.items()})
        builder.setupHorizontalHeader(ascent=round(ascent * em), descent=round(-0.2 * em))
        builder.setupNameTable({"familyName": "Blocks", "styleName": "Regular", "version": f"Version {version}"})
        builder.setupOS2(sTypoAscender=round(0.8 * em), usWinAscent=round(0.8 * em))
        builder.setupPost()
        if kern:
            addOpenTypeFeaturesFromString(builder.font, "feature kern { pos u41 u42 -50; } kern;")
        if rules:
            addOpenTypeFeaturesFromString(builder.font, rules)
        builder.save(path)
        return path

    def compare(self, one, two, **settings):
        line = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
            "capability": "font.inspect.compare@1", "settings": settings, "output_dir": self.tmp,
            "inputs": {"font": {"path": one}, "other": {"path": two}}}}) + "\n"
        reply = json.loads(subprocess.run([sys.executable, "-I", "-X", "utf8", ADAPTER], input=line, capture_output=True,
                                          text=True, encoding="utf-8").stdout)
        with open(reply["result"]["outputs"]["report"]["path"], encoding="utf-8") as f:
            return json.load(f)

    def varied(self, name, rules):
        """With an axis for its weight."""
        path = self.font(name, self.PLAIN)
        with TTFont(path) as font:
            builder = FontBuilder(font=font)
            builder.setupFvar([("wght", 100, 400, 900, "Weight")], [])
            addOpenTypeFeaturesFromString(font, rules)
            font.save(path)
        return path

    PLAIN = {"A": 0.6, "B": 0.55, "C": 0.5, "é": 0.5}

    def test_the_same_font_in_other_units_and_formats_has_not_changed(self):
        one = self.font("one.ttf", self.PLAIN)
        for other in (self.font("fine.ttf", self.PLAIN, em=2000), one):
            report = self.compare(one, other)
            self.assertTrue(report["same_layout"])
            self.assertEqual(report["advice"], ["Text will look and break as before."])
            self.assertEqual(set(report["facts"]) - {"units_per_em"}, set())
        web = os.path.join(self.tmp, "web.woff2")
        with TTFont(one) as font:
            font.flavor = "woff2"
            font.save(web)
        self.assertTrue(self.compare(one, web)["same_layout"])

    def test_new_missing_wider_and_redrawn_characters(self):
        old = self.font("old.ttf", self.PLAIN)
        new = self.font("new.ttf", {"A": 0.65, "B": 0.55, "C": 0.5, "Ж": 0.7}, shift=0.1, version="2.0")
        report = self.compare(old, new)
        self.assertEqual(report["characters"], {"before": 4, "after": 4, "removed": 1, "added": 1, "new_width": 1, "redrawn": 2,
                                                "new_kerning": 0})
        self.assertEqual((report["removed"][0]["character"], report["added"][0]["name"]), ("é", "Cyrillic capital letter zhe"))
        self.assertEqual(report["new_width"][0], {"character": "A", "code": "U+0041", "name": "Latin capital letter a",
                                                  "before": 0.6, "after": 0.65})
        self.assertEqual([row["character"] for row in report["redrawn"]], ["A", "B"])
        self.assertFalse(report["same_layout"])
        self.assertEqual(len(report["advice"]), 2)
        self.assertEqual(report["facts"], {"version": {"before": "Version 1.0", "after": "Version 2.0"}})

    def test_a_redrawn_letter_at_the_same_width_keeps_the_layout(self):
        report = self.compare(self.font("old.ttf", self.PLAIN), self.font("new.ttf", self.PLAIN, shift=0.1))
        self.assertTrue(report["same_layout"])
        self.assertIn("1 characters were redrawn at the same width", report["advice"][0])
        self.assertEqual(self.compare(os.path.join(self.tmp, "old.ttf"), os.path.join(self.tmp, "new.ttf"),
                                      tolerance=10)["characters"]["redrawn"], 0)

    def test_new_values_of_the_same_kerning_are_found(self):
        def kerned(name, rule, **more):
            return self.font(name, self.PLAIN, rules=f"feature kern {{ {rule} }} kern;", **more)

        old = kerned("old.ttf", "pos u42 u43 -80;")
        report = self.compare(old, kerned("new.ttf", "pos u42 u43 80;"))
        self.assertIs(report["same_layout"], False)
        self.assertEqual(report["new_kerning"], [{"pair": "BC", "before": -0.08, "after": 0.08}])
        self.assertEqual((report["features"], report["not_checked"]), ({"removed": [], "added": []}, []))
        self.assertIn("1 pairs of characters stand closer or farther apart", report["advice"][0])
        # The same spaces, written with classes or in other units, are no change.
        for other in (kerned("fine.ttf", "pos u42 u43 -160;", em=2000), kerned("class.ttf", "pos [u42] [u43] -80;"),
                      kerned("same.ttf", "enum pos [u42] [u43] -80;")):
            report = self.compare(old, other)
            self.assertIs(report["same_layout"], True, report["advice"])
        classes = "pos [u41 u42] [u43 uE9] -40; pos u41 u42 10;"
        report = self.compare(kerned("one.ttf", classes), kerned("two.ttf", "pos u41 uE9 -10; " + classes))
        self.assertEqual(report["new_kerning"], [{"pair": "Aé", "before": -0.04, "after": -0.01}])

    def test_other_rules_that_differ_are_not_called_the_same(self):
        ligature, optional = "feature liga { sub u41 u42 by u43; } liga;", "feature smcp { sub u41 by u42; } smcp;"
        plain = self.font("plain.ttf", self.PLAIN)
        report = self.compare(plain, self.font("liga.ttf", self.PLAIN, rules=ligature))
        self.assertEqual((report["same_layout"], report["not_checked"]), (None, ["liga (ligatures)"]))
        self.assertIn("was not checked", report["advice"][0])
        # Rules that a variable font swaps along its axes list several others at once.
        swap = ligature + ("lookup other { sub u41 by u42; } other; conditionset heavy { wght 600 900; } heavy; "
                           "variation rvrn heavy { lookup other; } rvrn;")
        self.assertEqual(self.compare(self.varied("v.ttf", swap), self.varied("w.ttf", swap))["not_checked"], [])
        self.assertEqual(self.compare(self.varied("v.ttf", swap), self.varied("w.ttf", swap.replace("by u42", "by uE9")))["not_checked"],
                         ["variations"])
        same = self.compare(self.font("a.ttf", self.PLAIN, rules=ligature), self.font("b.ttf", self.PLAIN, rules=optional + ligature))
        self.assertEqual((same["same_layout"], same["features"]["added"]), (True, ["smcp (small capitals)"]))
        # The rule is still called liga, but does something else.
        report = self.compare(self.font("a.ttf", self.PLAIN, rules=ligature), self.font("b.ttf", self.PLAIN, rules=ligature.replace("by u43", "by uE9")))
        self.assertEqual((report["same_layout"], report["features"]), (None, {"removed": [], "added": []}))

    def test_line_height_and_kerning(self):
        old = self.font("old.ttf", self.PLAIN, kern=True)
        report = self.compare(old, self.font("new.ttf", self.PLAIN, ascent=0.9))
        self.assertEqual(report["line_height"], {"ascent": {"before": 0.8, "after": 0.9}})
        self.assertEqual(report["features"], {"removed": ["kern (kerning)"], "added": []})
        self.assertFalse(report["same_layout"])
        self.assertEqual(len(report["advice"]), 2)


class SimplifyTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def run_on(self, *drawings, **settings):
        """The painted parts of the result as (outline, attributes), bottom to top, and the facts about it."""
        inputs = {}
        for port, body in zip(("vector", "other"), drawings):
            path = os.path.join(self.tmp, port + ".svg")
            with open(path, "w", encoding="utf-8") as f:
                f.write(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100" width="100" height="100">{body}</svg>')
            inputs[port] = {"path": path}
        line = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
            "capability": "vector.path.simplify@1", "settings": settings, "inputs": inputs, "output_dir": self.tmp}}) + "\n"
        reply = json.loads(subprocess.run([sys.executable, "-I", "-X", "utf8", ADAPTER], input=line, capture_output=True,
                                          text=True, encoding="utf-8").stdout)
        if "error" in reply:
            return reply["error"]["message"], None
        out = reply["result"]["outputs"]["vector"]
        self.root = ET.parse(out["path"]).getroot()
        parts = []
        for element in self.root.iter("{http://www.w3.org/2000/svg}path"):
            path = pathops.Path()
            parse_path(element.get("d"), path.getPen(glyphSet=None))
            parts.append((path, element.attrib))
        return parts, out["props"]

    @staticmethod
    def polygon(points):
        return '<path d="M' + "L".join(f"{x:.3f} {y:.3f}" for x, y in points) + 'Z" fill="#c00"/>'

    @staticmethod
    def rim(path, steps=40):
        """Points along an outline."""
        found, here = [], None
        for verb, points in path:
            if verb == pathops.PathVerb.LINE:
                found += [tuple(a + (b - a) * n / steps for a, b in zip(here, points[0])) for n in range(steps)]
            elif verb == pathops.PathVerb.CUBIC:
                p, q, r, s = here, *points
                found += [tuple((1 - t) ** 3 * p[i] + 3 * (1 - t) ** 2 * t * q[i] + 3 * (1 - t) * t * t * r[i] + t ** 3 * s[i]
                                for i in (0, 1)) for t in (n / steps for n in range(steps))]
            here = points[-1] if points else here
        return found

    def test_a_circle_of_a_thousand_points_becomes_a_few_curves(self):
        ring = [(50 + 40 * math.cos(a * math.tau / 1000), 50 + 40 * math.sin(a * math.tau / 1000)) for a in range(1000)]
        ((shape, look),), props = self.run_on(self.polygon(ring))
        self.assertEqual((props["points_before"], look["fill"]), (1000, "#cc0000"))
        self.assertLess(props["points_after"], 20)
        self.assertLess(max(abs(math.dist(p, (50, 50)) - 40) for p in self.rim(shape)), 0.2 / 100 * math.hypot(100, 100) * 1.1)
        # Nothing betrays where the outline begins: the curve arrives in the direction in which it left.
        points = [pts for verb, pts in shape if pts]
        start, leaves, arrives = points[0][0], points[1][0], points[-1][-2]
        one, two = (leaves[0] - start[0], leaves[1] - start[1]), (start[0] - arrives[0], start[1] - arrives[1])
        self.assertAlmostEqual(math.atan2(one[1], one[0]), math.atan2(two[1], two[0]), delta=0.05)

    def test_corners_stay_sharp_and_bumps_go(self):
        noise = random.Random(4)
        corners = [(10, 10), (90, 10), (90, 60), (50, 60), (50, 90), (10, 90)]
        rough = [(a[0] + (b[0] - a[0]) * n / 80 + (noise.uniform(-0.12, 0.12) if n else 0),
                  a[1] + (b[1] - a[1]) * n / 80 + (noise.uniform(-0.12, 0.12) if n else 0))
                 for a, b in zip(corners, corners[1:] + corners[:1]) for n in range(80)]
        ((shape, _),), props = self.run_on(self.polygon(rough), tolerance=0.3)
        self.assertEqual((props["points_before"], props["points_after"]), (480, 6))
        found = [pts[-1] for verb, pts in shape if pts]
        for corner in corners:
            self.assertLess(min(math.dist(corner, point) for point in found), 0.45, corner)

    def test_holes_lines_dots_and_scaled_groups(self):
        def ring(x, y, r, n=300, turn=1):
            return "M" + "L".join(f"{x + r * math.cos(turn * a * math.tau / n):.4f} {y + r * math.sin(turn * a * math.tau / n):.4f}" for a in range(n))
        wave = "M" + "L".join(f"{x / 5:.2f} {95 + 3 * math.sin(x / 40):.3f}" for x in range(500))
        parts, props = self.run_on(f'<path fill-rule="evenodd" d="{ring(40, 40, 30)}Z{ring(40, 40, 15)}Z"/>'
                                   f'<path d="{wave}" fill="none" stroke="#00f" stroke-width="2"/><path d="{ring(85, 15, 0.3)}Z"/>'
                                   f'<g transform="scale(0.1)"><path d="{ring(800, 500, 100)}Z"/></g>')
        rings, line, dot, scaled = parts
        rings[0].fillType = pathops.FillType.EVEN_ODD
        self.assertEqual([rings[0].contains(at) for at in ((40, 40), (62, 40), (75, 40))], [False, True, False])
        self.assertNotIn("Z", line[1]["d"])
        self.assertEqual((line[1]["stroke"], line[1]["fill"]), ("#0000ff", "none"))
        self.assertAlmostEqual(abs(dot[0].area), math.pi * 0.09, delta=0.03)
        self.assertAlmostEqual(abs(scaled[0].area), math.pi * 10000, delta=600)
        self.assertLess(props["points_after"], props["points_before"] / 12)

    @staticmethod
    def apart(point, a, b):
        """The distance of a point from a straight piece."""
        way = b[0] - a[0], b[1] - a[1]
        size = way[0] ** 2 + way[1] ** 2
        t = min(1, max(0, ((point[0] - a[0]) * way[0] + (point[1] - a[1]) * way[1]) / size)) if size else 0
        return math.dist(point, (a[0] + t * way[0], a[1] + t * way[1]))

    def test_the_tolerance_holds_where_a_group_stretches_one_direction(self):
        limit = 0.2 / 100 * math.hypot(100, 100)
        bend = [(1, 1), (1, 45), (1.04, 50), (1, 55), (1, 100)]
        wave = [(2.5 + 0.03 * math.sin(n / 5), 1 + n / 5) for n in range(480)]
        for transform, line, apply in (
                ("scale(20,1)", bend, lambda x, y: (20 * x, y)), ("scale(20,1)", wave, lambda x, y: (20 * x, y)),
                ("rotate(30) scale(20,1) rotate(-20)", bend, None), ("scale(0.5,40) scale(10,.025)", wave, None),
                ("matrix(1 0 18 1 0 0)", [(y / 50, x) for x, y in wave], lambda x, y: (x + 18 * y, y))):
            with self.subTest(transform=transform):
                path = '<path fill="none" stroke="#000" stroke-width="0.1" d="M' + "L".join(f"{x:.5f} {y:.5f}" for x, y in line) + '"/>'
                ((shape, _),), props = self.run_on(f'<g transform="{transform}">{path}</g>')
                self.assertLessEqual(props["points_after"], props["points_before"])
                if apply is None:
                    from fontTools.misc.transform import Transform
                    turn = Transform().rotate(math.radians(30)).scale(20, 1).rotate(math.radians(-20)) if "rotate" in transform else Transform(5, 0, 0, 1, 0, 0)
                    apply = lambda x, y: turn.transformPoint((x, y))
                seen = [apply(*p) for p in self.rim(shape, 400)] + [apply(*[pts[-1] for _, pts in shape if pts][-1])]
                for point in line:
                    self.assertLess(min(self.apart(apply(*point), a, b) for a, b in zip(seen, seen[1:])), limit * 1.1, point)

    def test_a_smaller_tolerance_keeps_more(self):
        flower = [(50 + (30 + 8 * math.sin(9 * a)) * math.cos(a), 50 + (30 + 8 * math.sin(9 * a)) * math.sin(a))
                  for a in (n * math.tau / 2000 for n in range(2000))]
        off, used = [], []
        for tolerance in (0.02, 0.2, 1.5):
            ((shape, _),), props = self.run_on(self.polygon(flower), tolerance=tolerance)
            used.append(props["points_after"])
            off.append(max(min(math.dist(p, q) for q in flower) for p in self.rim(shape, 8)))
            self.assertLess(off[-1], tolerance / 100 * math.hypot(100, 100) * 1.1 + 0.13)     # the points are that far apart
        self.assertEqual(used, sorted(used, reverse=True))
        self.assertIn("no outlines", self.run_on("")[0])


sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_glyph_sheet import GlyphSheetTests  # noqa: E402, F401

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_edit_metrics import FontMetricsTests  # noqa: E402,F401

class OffsetTests(unittest.TestCase):
    page = 'viewBox="0 0 100 100" width="100" height="100"'

    packed = staticmethod(bytes)

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def run_on(self, *drawings, **settings):
        """The painted parts of the result as (outline, attributes), bottom to top, and the facts about it."""
        inputs = {}
        for port, body in zip(("vector", "other"), drawings):
            path = os.path.join(self.tmp, port + ".svg")
            with open(path, "wb") as f:
                f.write(self.packed(f'<svg xmlns="http://www.w3.org/2000/svg" {self.page}>{body}</svg>'.encode()))
            inputs[port] = {"path": path}
        line = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
            "capability": "vector.path.offset@1", "settings": settings, "inputs": inputs, "output_dir": self.tmp}}) + "\n"
        reply = json.loads(subprocess.run([sys.executable, "-I", "-X", "utf8", ADAPTER], input=line, capture_output=True,
                                          text=True, encoding="utf-8").stdout)
        if "error" in reply:
            return reply["error"]["message"], None
        out = reply["result"]["outputs"]["vector"]
        self.root = ET.parse(out["path"]).getroot()
        parts = []
        for element in self.root.iter("{http://www.w3.org/2000/svg}path"):
            path = pathops.Path()
            parse_path(element.get("d"), path.getPen(glyphSet=None))
            parts.append((path, element.attrib))
        return parts, out["props"]

    def test_lettering_in_any_font_of_a_kind_gets_one(self):
        text = '<text x="5" y="50" font-size="30" {}>Hi</text>'
        for look in ("", 'font-family="sans-serif"', 'font-family="No Such Font, monospace"', 'font-family="cursive"'):
            parts, props = self.run_on(text.format(look))
            self.assertIsNotNone(props, parts)
            self.assertEqual(len(parts), 2, look)       # the line around the letters, and the letters
        named = text.format('font-family="No Such Font"')
        for drawing in (named, named + text.format('font-family="sans-serif"')):
            self.assertIn("convert the text to outlines", self.run_on(drawing)[0])
        self.packed = gzip.compress         # the same has to go for a compressed SVG
        for drawing in (named, named + text.format('font-family="sans-serif"')):
            self.assertIn("convert the text to outlines", self.run_on(drawing)[0])
        self.assertIsNotNone(self.run_on(text.format('font-family="No Such Font, sans-serif"'))[1])

    def test_the_spare_font_does_not_depend_on_the_order_of_the_list(self):
        sys.path.insert(0, os.path.dirname(ADAPTER))
        self.addCleanup(sys.path.remove, os.path.dirname(ADAPTER))
        import icon_font
        names = ["Wingdings", "Noto Color Emoji", "Zapfino", "Blackadder", "Courier New"]
        for order in (names, names[::-1]):
            listed = "\n".join(f"/fonts/{n}.ttf: '{name} (English, United States)', 0, Normal, 400, Normal" for n, name in enumerate(order))
            with mock.patch.object(icon_font, "_usvg", return_value="usvg"), \
                    mock.patch.object(icon_font.subprocess, "run", return_value=mock.Mock(stdout=listed)):
                kinds = icon_font._any_of_a_kind("a.svg", "b.svg")
            self.assertEqual((kinds["--sans-serif-family"], kinds["--monospace-family"]), ("Blackadder", "Courier New"))

    def test_a_border_has_the_exact_width(self):
        circle, square = '<circle cx="50" cy="50" r="30"/>', '<rect x="30" y="30" width="40" height="40"/>'
        for drawing, settings, area in (
                (circle, {"distance": 5}, math.pi * 35 ** 2), (circle, {"distance": -5}, math.pi * 25 ** 2),
                (square, {"distance": 5, "corners": "miter"}, 50 ** 2),
                (square, {"distance": 5}, 40 ** 2 + 4 * 40 * 5 + math.pi * 25),
                (square, {"distance": 5, "corners": "bevel"}, 50 ** 2 - 4 * 25 / 2)):
            with self.subTest(drawing=drawing, settings=settings):
                ((shape, look),), _ = self.run_on(drawing, keep_drawing=False, **settings)
                self.assertAlmostEqual(abs(shape.area), area, delta=area * 0.003)
                self.assertEqual(look["fill"], "#ffffff")

    def test_the_border_is_behind_everything_visible(self):
        drawing = ('<circle cx="30" cy="50" r="15" fill="none" stroke="#c00" stroke-width="6"/><path d="M60 50H95" stroke="#00c" '
                   'stroke-width="4"/>')
        parts, props = self.run_on(drawing, distance=4)
        border = parts[0][0]
        self.assertEqual((parts[0][1]["id"], len(parts), props["shapes"]), ("outline", 3, 1))
        for x, y, inside in ((30, 50, True), (9, 50, True), (7, 50, False), (70, 55, True), (70, 57, False), (54, 50, False)):
            self.assertEqual(border.contains((x, y)), inside, (x, y))
        ring, _ = self.run_on(drawing, distance=4, fill_holes=False)
        self.assertFalse(ring[0][0].contains((30, 50)))
        self.assertEqual(len(list(self.run_on(drawing, distance=9)[0][0][0].contours)), 1)        # the two borders have joined

    def test_the_page_grows_and_a_cut_line_is_only_a_line(self):
        parts, props = self.run_on('<rect width="100" height="100"/>', distance=10, show="line", color="#f0f", keep_drawing=False)
        self.assertEqual((self.root.get("viewBox"), props["width"]), ("-10.25 -10.25 120.5 120.5", 120.5))
        self.assertEqual({key: value for key, value in parts[0][1].items() if key != "d"},
                         {"id": "outline", "fill": "none", "stroke": "#f0f", "stroke-width": "0.5", "stroke-linejoin": "round"})
        self.run_on('<rect x="40" y="40" width="9" height="9"/>', distance=3)
        self.assertEqual(self.root.get("viewBox"), "0 0 100 100")

    def test_the_line_is_inside_the_page_with_all_of_its_width(self):
        square = '<rect width="100" height="100"/>'
        for settings, box in (({"distance": 3}, "-5 -5 110 110"), ({"distance": 3, "corners": "miter"}, "-5 -5 110 110"),
                              ({"distance": -1}, "-1 -1 102 102"), ({"distance": -10}, "0 0 100 100")):
            with self.subTest(settings=settings):
                self.run_on(square, show="line", line_width=4, **settings)
                self.assertEqual(self.root.get("viewBox"), box)
        # The tip of a pointed corner reaches farther than half of the line.
        self.run_on('<path d="M0 0H100L50 100Z"/>', distance=1, show="line", line_width=6, corners="miter", keep_drawing=False)
        bottom = sum(float(n) for n in self.root.get("viewBox").split()[1::2])
        self.assertAlmostEqual(bottom, 100 + (1 + 3) * math.hypot(1, 2), delta=0.05)

    def test_units_and_the_printed_size_stay_when_the_page_has_a_size_of_its_own(self):
        """100 units on 50 mm: 6 units are 3 mm on paper, whatever the page is measured in."""
        pixel = 25.4 / 96
        for page, paper in (('viewBox="0 0 100 100" width="50mm" height="50mm"', 50), ('viewBox="0 0 100 100" width="2in" height="2in"', 50.8),
                            ('viewBox="0 0 100 100" width="400" height="400"', 400 * pixel), ('viewBox="0 0 100 100"', 100 * pixel)):
            with self.subTest(page=page):
                self.page = page
                parts, props = self.run_on('<rect width="100" height="100" fill="#c00"/>', distance=6)
                self.assertEqual(self.root.get("viewBox"), "-6 -6 112 112")
                self.assertAlmostEqual(float(self.root.get("width")) * pixel, paper * 1.12, delta=0.01)
                self.assertAlmostEqual(props["width"], float(self.root.get("width")), delta=0.001)
                self.assertAlmostEqual(parts[0][0].bounds[2], 106, delta=0.05)
                # The drawing inside is as large as before.
                zoom = 1.0
                for group in self.root.find("*[@id='drawing']").iter("{http://www.w3.org/2000/svg}g"):
                    numbers = [float(n) for n in re.findall(r"[-.\de]+", group.get("transform", "1").partition("(")[2])] or [1.0]
                    zoom *= numbers[0]
                self.assertAlmostEqual(parts[1][0].bounds[2] * zoom, 100, delta=0.01)
        self.page = 'viewBox="0 0 100 100" width="50mm" height="50mm"'
        self.run_on('<rect width="100" height="100"/>', distance=3, show="line", line_width=4)
        self.assertEqual(self.root.get("viewBox"), "-5 -5 110 110")
        self.assertAlmostEqual(float(self.root.get("width")) * pixel, 55, delta=0.01)
        self.page = 'viewBox="0 0 200 100" width="100" height="100"'                 # fitted into the page
        shape = self.run_on('<rect width="200" height="100"/>', distance=10, keep_drawing=False)[0][0][0]
        self.assertAlmostEqual(shape.bounds[2] - shape.bounds[0], 220, delta=0.1)

    def test_each_shape_keeps_its_colour_and_thin_ones_vanish(self):
        drawing = ('<rect x="10" y="10" width="20" height="20" fill="#c00" fill-opacity="0.5"/><circle cx="70" cy="70" r="10" fill="#00c"/>'
                   '<path d="M10 90H90" stroke="#0c0" stroke-width="2"/>')
        parts, props = self.run_on(drawing, apply="each-shape", distance=-2)
        self.assertEqual([look["fill"] for _, look in parts], ["#cc0000", "#0000cc"])
        self.assertEqual((props["vanished"], parts[0][1]["fill-opacity"]), (1, "0.5"))
        self.assertAlmostEqual(abs(parts[0][0].area), 16 ** 2, delta=1)
        self.assertEqual(len(self.run_on(drawing, apply="each-shape", distance=2)[0]), 3)
        self.assertIn("nothing is left", self.run_on('<path d="M10 90H90" stroke="red" stroke-width="2"/>', distance=-3)[0])
        self.assertIn("distance is 0", self.run_on(drawing, distance=0)[0])


if __name__ == "__main__":
    unittest.main()
