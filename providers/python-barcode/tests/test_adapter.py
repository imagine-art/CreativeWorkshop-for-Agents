"""Provider tests for python-barcode adapter."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET

ADAPTER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "adapter.py")


class BarcodeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.txt = os.path.join(self.tmp, "sku.txt")
        with open(self.txt, "w", encoding="utf-8") as f:
            f.write("CW-2026-001\n")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def call(self, *requests):
        lines = "".join(json.dumps({"jsonrpc": "2.0", "id": i, **r}) + "\n" for i, r in enumerate(requests))
        env = {**os.environ, "PYTHONUTF8": "1"}
        out = subprocess.run([sys.executable, "-I", "-X", "utf8", ADAPTER], input=lines, capture_output=True,
                             text=True, encoding="utf-8", env=env).stdout
        return [json.loads(line) for line in out.splitlines()]

    def test_generates_code128_svg(self):
        vec = self.call({"method": "invoke", "params": {
            "capability": "design.code.barcode@1",
            "settings": {"symbology": "code128", "write_text": True, "foreground": "#000000", "background": "#ffffff"},
            "inputs": {"text": {"path": self.txt, "format": "txt"}}, "output_dir": self.tmp,
        }})[0]["result"]["outputs"]["vector"]
        with open(vec["path"], encoding="utf-8") as f:
            self.assertIn("<svg", f.read())
        self.assertEqual(vec["props"]["symbology"], "code128")

    def invoke(self, text, symbology="code128"):
        path = os.path.join(self.tmp, "input.txt")
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
        return self.call({"method": "invoke", "params": {
            "capability": "design.code.barcode@1", "settings": {"symbology": symbology},
            "inputs": {"text": {"path": path, "format": "txt"}}, "output_dir": self.tmp,
        }})[0]

    def assert_empty_input_error(self, text):
        error = self.invoke(text)["error"]
        self.assertIn("barcode text input is empty", error["message"])
        self.assertNotIn("index", error["message"])        # not the raw IndexError
        self.assertNotEqual(error["data"]["code"], "provider.unsupported")

    def test_empty_file_gives_a_clear_error(self):
        self.assert_empty_input_error("")

    def test_blank_file_gives_a_clear_error(self):
        self.assert_empty_input_error("  \n")

    def test_several_lines_are_not_dropped(self):
        self.assertIn("has 2", self.invoke("SKU-1\n\nSKU-2\n")["error"]["message"])
        padded = self.invoke("\n  SKU-1  \n\n")
        self.assertEqual(padded["result"]["outputs"]["vector"]["props"]["code"], "SKU-1")

    def test_code128_preserves_separators_at_the_ends(self):
        for code in ("\x1d10ABC", "10ABC\x1d", "\x1e10ABC\x1f"):
            with self.subTest(code=code):
                vector = self.invoke(code + "\r\n")["result"]["outputs"]["vector"]
                self.assertEqual(vector["props"]["code"], code)
                ET.parse(vector["path"])

    def test_separators_inside_a_code_do_not_end_the_line(self):
        code = "10LOT42\x1d21SERIAL7"           # a GS1 separator, after a value that can have any length
        vector = self.invoke(code + "\r\n")["result"]["outputs"]["vector"]
        self.assertEqual(vector["props"]["code"], code)
        words = [node.text for node in ET.parse(vector["path"]).iter() if node.tag.endswith("text")]      # valid XML
        self.assertEqual(words, ["10LOT42 21SERIAL7"])
        for end in "\r\f\u2028":
            self.assertIn("has 2", self.invoke(f"SKU-1{end}SKU-2")["error"]["message"])

    def test_wrong_check_digit_or_extra_digits_are_rejected(self):
        for symbology, good in (("ean13", "4006381333931"), ("ean8", "96385074"), ("upca", "036000291452")):
            wrong = good[:-1] + str((int(good[-1]) + 1) % 10)
            for text in (wrong, good + "5"):
                res = self.invoke(text, symbology)
                self.assertIn(good, res.get("error", {}).get("message", ""), (text, res))
            for text in (good, good[:-1]):
                self.assertEqual(self.invoke(text, symbology)["result"]["outputs"]["vector"]["props"]["code"], good)

    def test_product_codes_can_be_written_the_way_they_are_printed(self):
        def drawn(text, symbology):
            vector = self.invoke(text, symbology)["result"]["outputs"]["vector"]
            with open(vector["path"], encoding="utf-8") as f:
                return vector["props"]["code"], f.read()

        plain = drawn("9783161484100", "ean13")
        for text in ("978-3-16-148410-0", "978 3 16 148410 0", "978\u20133\u201316\u2013148410\u20130",
                     "\u0669\u0667\u0668\u0663\u0661\u0666\u0661\u0664\u0668\u0664\u0661\u0660\u0660"):
            with self.subTest(text=text):
                self.assertEqual(drawn(text, "ean13"), plain)
        self.assertEqual(drawn("0 36000 29145 2", "upca")[0], "036000291452")
        self.assertIn("expected '9783161484100'", self.invoke("978-3-16-148410-5", "ean13")["error"]["message"])
        self.assertEqual(drawn("A-1 B", "code39")[0], "A-1 B")      # here they are part of the code

    def test_text_written_by_powershell(self):
        with open(self.txt, "w", encoding="utf-16") as f:
            f.write("SKU-12345\n")
        reply = self.call({"method": "invoke", "params": {
            "capability": "design.code.barcode@1", "settings": {},
            "inputs": {"text": {"path": self.txt, "format": "txt"}}, "output_dir": self.tmp}})[0]
        self.assertEqual(reply["result"]["outputs"]["vector"]["props"]["code"], "SKU-12345")

    def test_normal_code_still_produces_svg(self):
        vec = self.invoke("SKU-12345\n")["result"]["outputs"]["vector"]
        with open(vec["path"], encoding="utf-8") as f:
            self.assertIn("<svg", f.read())

    def test_code39_encodes_only_the_input(self):
        path = os.path.join(self.tmp, "code39.txt")
        with open(path, "w", encoding="utf-8") as f:
            f.write("ABC123")
        vec = self.call({"method": "invoke", "params": {
            "capability": "design.code.barcode@1", "settings": {"symbology": "code39"},
            "inputs": {"text": {"path": path, "format": "txt"}}, "output_dir": self.tmp,
        }})[0]["result"]["outputs"]["vector"]
        self.assertEqual(vec["props"]["code"], "ABC123")

    def test_byte_order_mark_is_ignored(self):
        vec = self.invoke("\ufeffSKU-12345\n")["result"]["outputs"]["vector"]
        self.assertEqual(vec["props"]["code"], "SKU-12345")

    def colored(self, **colors):
        reply = self.call({"method": "invoke", "params": {
            "capability": "design.code.barcode@1", "settings": colors,
            "inputs": {"text": {"path": self.txt, "format": "txt"}}, "output_dir": self.tmp}})[0]
        if "error" in reply:
            return reply["error"]["message"]
        with open(reply["result"]["outputs"]["vector"]["path"], encoding="utf-8") as f:
            return f.read()

    def test_colors_that_would_hide_the_bars(self):
        for colors, message in (({"background": "#12345"}, "background must be a hex colour"),
                                ({"foreground": "rgb(1,2"}, "foreground must be a hex colour"),
                                ({"foreground": "transparent"}, "foreground must be a hex colour"),
                                ({"foreground": "#FFF"}, "both #FFF"),
                                ({"foreground": "black", "background": "#000"}, "both black"),
                                ({"foreground": "blurple"}, "foreground must be a hex colour"),
                                ({"foreground": "navy", "background": "Navy"}, "both navy")):
            with self.subTest(colors=colors):
                self.assertIn(message, self.colored(**colors))

    def test_colors_people_write(self):
        self.assertIn("fill:#224488;", self.colored(foreground="224488"))
        self.assertIn("fill:navy;", self.colored(foreground="navy"))
        svg = self.colored(background="transparent")
        self.assertIn('style="fill:none"', svg)
        self.assertNotIn("transparent", svg)


if __name__ == "__main__":
    unittest.main()
