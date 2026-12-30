"""Run in the tool's own environment: .cw/envs/hyperglot/bin/python -I providers/hyperglot/tests/test_adapter.py"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

from fontTools.feaLib.builder import addOpenTypeFeaturesFromString
from fontTools.fontBuilder import FontBuilder
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.ttLib import TTCollection, TTFont
from hyperglot.language import Language
import hyperglot.language

hyperglot.language.LANGUAGE_CACHE_FILE = os.devnull
ADAPTER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "adapter.py")


def needed(code):
    orthography = Language(code).get_check_orthographies(["primary"])[0]
    return sorted({c for text in orthography.base_chars + orthography.base_marks for c in text} | {" "})


class LanguageTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def font(self, name, characters, joins=(), same="", positions=False):
        """A font of empty glyphs. joins lists the positions (init, medi, fina) that have a shape of their own."""
        cmap = {ord(c): f"u{ord(c):04X}" for c in characters}
        cmap[0x200D] = "u200D"
        order = [".notdef", *cmap.values()]
        arabic = [g for code, g in cmap.items() if 0x600 <= code <= 0x6FF]
        arabic = [g for g in arabic if chr(int(g[1:], 16)) not in same]
        order += [f"{g}.{position}" for position in joins for g in arabic]
        builder = FontBuilder(1000, isTTF=True)
        builder.setupGlyphOrder(order)
        builder.setupCharacterMap(cmap)
        builder.setupGlyf({g: TTGlyphPen(None).glyph() for g in order})
        builder.setupHorizontalMetrics({g: (500, 0) for g in order})
        builder.setupHorizontalHeader()
        builder.setupNameTable({"familyName": name, "styleName": "Regular"})
        builder.setupOS2()
        builder.setupPost()
        if joins:
            rules = "".join(f"feature {p} {{ {' '.join(f'sub {g} by {g}.{p};' for g in arabic)} }} {p};"
                            for p in joins)
            addOpenTypeFeaturesFromString(builder.font, "languagesystem DFLT dflt; languagesystem arab dflt;" + rules)
        if positions:       # a font with its own positioning rules: the shaper then places no accent by guesswork
            first = order[1]
            addOpenTypeFeaturesFromString(builder.font, f"feature kern {{ pos {first} {first} -10; }} kern;")
        path = os.path.join(self.tmp, name + ".ttf")
        builder.save(path)
        return path

    def run_on(self, path, **settings):
        out = tempfile.mkdtemp(dir=self.tmp)
        request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
            "capability": "font.inspect.languages@1", "settings": settings, "output_dir": out,
            "inputs": {"font": {"path": path}}}}
        process = subprocess.run([sys.executable, "-I", "-X", "utf8", ADAPTER], input=json.dumps(request) + "\n",
                                 capture_output=True, text=True, encoding="utf-8", cwd=self.tmp)
        reply = json.loads(process.stdout)
        if "error" in reply:
            return reply["error"]["message"]
        with open(reply["result"]["outputs"]["report"]["path"], encoding="utf-8") as f:
            return json.load(f)

    def codes(self, report, script):
        return [entry["code"] for entry in report["scripts"].get(script, [])]

    def test_two_requests_do_not_share_a_fonts_results(self):
        calls = []
        for name, letters in (("English", needed("eng")), ("Incomplete", "a")):
            calls.append(json.dumps({"jsonrpc": "2.0", "id": name, "method": "invoke", "params": {
                "capability": "font.inspect.languages@1", "settings": {"languages": "eng"},
                "inputs": {"font": {"path": self.font(name, letters)}}, "output_dir": tempfile.mkdtemp(dir=self.tmp)}}))
        process = subprocess.run([sys.executable, "-I", "-X", "utf8", ADAPTER], input="\n".join(calls) + "\n",
                                 capture_output=True, text=True, encoding="utf-8", cwd=self.tmp, check=True)
        results = []
        for line in process.stdout.splitlines():
            with open(json.loads(line)["result"]["outputs"]["report"]["path"], encoding="utf-8") as report:
                results.append(json.load(report)["checked"][0]["supported"])
        self.assertEqual(results, [True, False])

    def test_lists_languages_and_names_what_is_missing(self):
        path = self.font("English", needed("eng"))
        report = self.run_on(path, languages="eng, Vietnamese")
        self.assertEqual(report["font"], "English")
        self.assertIn("eng", self.codes(report, "Latin"))
        self.assertNotIn("vie", self.codes(report, "Latin"))
        english, vietnamese = report["checked"]
        self.assertEqual((english["code"], english["supported"]), ("eng", True))
        self.assertEqual((vietnamese["code"], vietnamese["supported"]), ("vie", False))
        missing = vietnamese["orthographies"][0]["missing_characters"]
        self.assertTrue(any(item.endswith("đ") for item in missing), missing)
        speakers = [entry["speakers"] or 0 for entry in report["scripts"]["Latin"]]
        self.assertEqual(speakers, sorted(speakers, reverse=True))

    def test_urdu_that_reuses_final_shapes_is_supported(self):
        report = self.run_on(self.font("Joined", needed("urd"), joins=("init", "medi")), languages="urd")
        self.assertTrue(report["checked"][0]["supported"], report["checked"])
        self.assertIn("urd", self.codes(report, "Arabic"))

    def test_letters_that_look_the_same_joined_are_not_a_fault(self):
        path = self.font("Arial-like", needed("urd"), joins=("init", "medi"), same="\u0637\u0638")
        self.assertTrue(self.run_on(path, languages="urd")["checked"][0]["supported"])
        other = self.font("Gap", needed("urd"), joins=("init", "medi"), same="\u0628")
        checked = self.run_on(other, languages="urd")["checked"][0]
        self.assertFalse(checked["supported"])
        self.assertTrue(checked["orthographies"][0]["problem"].endswith("missing joining forms for: \u0628"))

    def test_urdu_needs_both_the_first_and_the_middle_shapes(self):
        for joins in (("fina",), ("init",), ("medi",), ("init", "fina"), ("medi", "fina")):
            path = self.font("Half-" + "-".join(joins), needed("urd"), joins=joins)
            self.assertFalse(self.run_on(path, languages="urd")["checked"][0]["supported"], joins)

    def test_each_way_of_writing_a_language_is_judged_on_its_own(self):
        first = Language("bsc").get_check_orthographies(["primary"])[0]
        characters = {c for text in first.base_chars + first.base_marks for c in text} | {" "}
        checked = self.run_on(self.font("Bassari", sorted(characters)), languages="bsc")["checked"][0]
        self.assertTrue(checked["supported"])
        for orthography in checked["orthographies"]:
            self.assertEqual(orthography["supported"], not orthography["missing_characters"], checked)
        self.assertEqual({o["supported"] for o in checked["orthographies"]}, {True, False})

    def test_a_name_is_not_mistaken_for_another_languages_code(self):
        path = self.font("English", needed("eng"))
        self.assertEqual(self.run_on(path, languages="Tem")["checked"][0]["code"], "kdh")
        self.assertEqual(self.run_on(path, languages="tem")["checked"][0]["code"], "tem")

    def test_accented_letters_that_are_in_the_font_need_no_mark_rules(self):
        marks = "\u0300\u0301\u0304\u0306\u0308\u0313\u0314\u0342\u0345"
        path = self.font("Greek", sorted(set(needed("grc")) | set(marks)), positions=True)
        checked = self.run_on(path, languages="grc")["checked"][0]
        self.assertTrue(checked["supported"], checked)

    def test_names_the_joined_letters_a_font_cannot_form(self):
        checked = self.run_on(self.font("Flat", needed("hin")), languages="hin")["checked"][0]
        self.assertFalse(checked["supported"])
        self.assertIn("these letters do not join: ", checked["orthographies"][0]["problem"])
        self.assertLess(len(checked["orthographies"][0]["problem"]), 400)

    def test_urdu_letters_that_never_join_are_not_support(self):
        report = self.run_on(self.font("Loose", needed("urd")), languages="Urdu")
        checked = report["checked"][0]
        self.assertFalse(checked["supported"])
        self.assertEqual(checked["orthographies"][0]["missing_characters"], [])
        self.assertIn("join", checked["orthographies"][0]["problem"])
        self.assertEqual(self.codes(report, "Arabic"), [])

    def test_reads_web_fonts_and_collections(self):
        plain = self.font("English", needed("eng"))
        other = self.font("Greek", needed("ell"))
        web = os.path.join(self.tmp, "web.woff2")
        with TTFont(plain) as font:
            font.flavor = "woff2"
            font.save(web)
        report = self.run_on(web)
        self.assertIsInstance(report, dict, report)
        self.assertIn("eng", self.codes(report, "Latin"))
        both = os.path.join(self.tmp, "both.ttc")
        collection = TTCollection()
        collection.fonts = [TTFont(plain), TTFont(other)]
        collection.save(both)
        self.assertEqual(self.run_on(both, face=1)["font"], "Greek")
        self.assertIn("ell", self.codes(self.run_on(both, face=1), "Greek"))
        self.assertIn("could not be read", self.run_on(both, face=5))

    def test_refuses_what_it_cannot_answer_and_leaves_nothing_behind(self):
        path = self.font("English", needed("eng"))
        self.assertEqual(self.run_on(path, languages="Arabic, fas")["checked"][0]["code"], "arb")
        self.assertIn("unknown language: klingonese", self.run_on(path, languages="klingonese"))
        self.assertIn("one font", self.run_on(path, face=1))
        broken = os.path.join(self.tmp, "broken.ttf")
        with open(broken, "wb") as f:
            f.write(b"not a font")
        self.assertIn("could not be read", self.run_on(broken))
        self.run_on(path)
        self.assertNotIn(".hyperglot-cache", os.listdir(self.tmp))


if __name__ == "__main__":
    unittest.main()
