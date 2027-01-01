"""Tests for vector.svg.validate."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
sys.path.insert(0, SRC)
import svg_validate  # noqa: E402

ADAPTER = os.path.join(SRC, "adapter.py")


class SvgValidateTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def invoke(self, svg_text, settings=None):
        src = os.path.join(self.tmp, "in.svg")
        out_dir = tempfile.mkdtemp(dir=self.tmp)
        with open(src, "w", encoding="utf-8") as f:
            f.write(svg_text)
        req = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "invoke",
            "params": {
                "capability": "vector.svg.validate@1",
                "settings": settings or {},
                "inputs": {"vector": {"path": src, "format": "svg"}},
                "output_dir": out_dir,
            },
        }
        proc = subprocess.run(
            [sys.executable, "-I", "-X", "utf8", ADAPTER],
            input=json.dumps(req) + "\n",
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
        )
        reply = json.loads(proc.stdout.splitlines()[0])
        self.assertIn("result", reply, reply)
        report_path = reply["result"]["outputs"]["report"]["path"]
        with open(report_path, encoding="utf-8") as f:
            return json.load(f)

    def test_clean_svg_is_valid(self):
        svg = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100"><defs><linearGradient id="g"/></defs><path d="M 0 0 L 100 100 Z" fill="url(#g)" transform="translate(5, 10)"/></svg>'
        report = self.invoke(svg)
        self.assertTrue(report["valid"])
        self.assertEqual(report["error_count"], 0)
        self.assertEqual(report["warning_count"], 0)
        self.assertEqual(report["id_count"], 1)

    def test_malformed_xml_reports_parse_error(self):
        report = self.invoke("<svg><rect></svg>")
        self.assertFalse(report["valid"])
        self.assertEqual(report["issues"][0]["code"], "svg.xml-parse-error")

    def test_invalid_viewbox_and_dimensions(self):
        svg = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 -10 50" width="-5px"></svg>'
        report = self.invoke(svg)
        codes = {i["code"] for i in report["issues"]}
        self.assertFalse(report["valid"])
        self.assertIn("svg.invalid-viewbox", codes)
        self.assertIn("svg.invalid-dimension", codes)

    def test_duplicate_ids_and_broken_references(self):
        svg = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 50 50"><rect id="a"/><circle id="a" fill="url(#missing)"/><use href="#nope"/></svg>'
        report = self.invoke(svg)
        codes = [i["code"] for i in report["issues"]]
        self.assertFalse(report["valid"])
        self.assertIn("svg.duplicate-id", codes)
        self.assertEqual(codes.count("svg.broken-reference"), 2)

    def test_invalid_path_and_transform(self):
        svg = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 50 50"><path d="L 10 20" transform="bogus(10)"/></svg>'
        report = self.invoke(svg)
        codes = {i["code"] for i in report["issues"]}
        self.assertIn("svg.invalid-path", codes)
        self.assertIn("svg.invalid-transform", codes)

    def path_issues(self, d):
        report = self.invoke(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 50 50"><path d="{d}"/></svg>')
        return [i["message"] for i in report["issues"]]

    def test_compact_arc_flags_are_valid(self):
        for d in ("M0 0a1 1 0 0 1 10 10", "M0 0a1 1 0 01 10 10", "M0 0a1 1 0 0110 10", "M0 0a1 1 0 01.5.5",
                  "M0 0A1,1,0,1,0-5-5 1 1 0 00 3 3z", "M1e1-2.5L3 4.5.5.5"):
            with self.subTest(d=d):
                self.assertEqual(self.path_issues(d), [])

    def test_broken_arcs_are_reported(self):
        for d in ("M0 0a1 1 0 2 1 10 10", "M0 0a1 1 0 0 1 10", "M0 0a1 1 0 01"):
            with self.subTest(d=d):
                self.assertEqual(len(self.path_issues(d)), 1)

    def test_security_checks_toggle(self):
        svg = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 50 50"><script>alert(1)</script><rect onclick="x()"/><a href="javascript:void(0)"/></svg>'
        flagged = self.invoke(svg, {"check_security": True})
        codes = {i["code"] for i in flagged["issues"]}
        self.assertFalse(flagged["valid"])
        self.assertIn("svg.inline-script", codes)
        self.assertIn("svg.event-handler", codes)
        self.assertIn("svg.javascript-url", codes)

        relaxed = self.invoke(svg, {"check_security": False})
        self.assertTrue(relaxed["valid"])

    def test_strict_mode_fails_on_warnings(self):
        svg = '<svg viewBox="0 0 50 50"><foreignObject width="10" height="10"/></svg>'
        normal = self.invoke(svg, {"strict": False})
        self.assertTrue(normal["valid"])
        self.assertGreaterEqual(normal["warning_count"], 2)

        strict = self.invoke(svg, {"strict": True})
        self.assertFalse(strict["valid"])

    def test_max_issues_truncates(self):
        rects = "".join(f'<rect id="dup"/>' for _ in range(10))
        svg = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 10 10">{rects}</svg>'
        report = self.invoke(svg, {"max_issues": 3})
        self.assertEqual(len(report["issues"]), 3)
        self.assertTrue(report["truncated"])
        self.assertEqual(report["error_count"], 9)
