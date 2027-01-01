"""Runs the adapter on fonts built from the sample font, by changing one table at a time."""
import base64
import contextlib
import io
import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
ADAPTER = os.path.join(os.path.dirname(HERE), "src", "adapter.py")
SAMPLE = os.path.join(ROOT, "conformance", "fixtures", "font", "sample.ttf")
sys.path.insert(0, os.path.dirname(ADAPTER))
import adapter  # noqa: E402

# One letter of the sample font. Writing a .woff2 file needs a package this tool does not use.
WOFF2 = base64.b64decode(
    "d09GMgABAAAAAADgAAoAAAAAAhAAAACaAAEAAAAAAAAAAAAAAAAAAAAAAAAAAAAABmAANAocNgE2AiQDBgsGAAQgBQYHIBtvARCeBXZM"
    "m0ozW0G8hTk5iIf/v9+3T/yeqOUP+NFEio3YAEiapYbeNIHkTZKv2ETAWXKD44hiSQBDDPOApmEHbNZkWi6qvIksNBnAnQ0PHk5uAonC"
    "mRI40ya0FngYo4fHuwCQoBFoLAANiN4t9nt+/h0IBD9+6vD6T9UnfOyfzjxKOUqCoKYR+Wg2JwEAiPkrkM4dgBT6UgE=")
# One letter with the other kind of outlines, CFF.
CFF_WOFF2 = base64.b64decode(
    "d09GMk9UVE8AAAEcAAkAAAAAAmAAAADYAAEAAAAAAAAAAAAAAAAAAAAAAAAAAAAADVIGYAA0ATYCJAMIBAYFTgcgG7sByJ4HdsPHEWHF"
    "Jh4gjNDEnHieWkPf370wORSaUKhM1LkQqqQ1CkiqKlPNkigXHVz7v6SeeCJ2ybrBcUQBSKyh5RT4ONgkg0NuO9AtyDKqEE0kKa0kIyue"
    "/PBDx0Pejj4CMR81GZjpx2eTK/qjq25US5uXOjRkgG0Vdu35aBYUVIyrgnGNWTQawd5/2P3v/xsBQVh7eH1+OLTx7lrfw7vuFzMoX/IF"
    "VQGhzlqhtDjLFwEApLQA+1Q0lgREEFB0iSpNjyi6sWJQb3uKulzrwLlLj905dq8CAAA=")
# The first font with a GSUB table that is cut short.
BROKEN_WOFF2 = base64.b64decode(
    "d09GMgABAAAAAADsAAsAAAAAAjQAAAChAAEAAAAAAAAAAAAAAAAAAAAAAAAAAAAAHBIGYAA0Chw2ATYCJAMGCwYABCAFBgcgG4EBEJ4H"
    "dsPHCT7qxCEcq5a2EA//f5n3lS2V9vgAD+0mXSxxjmg1K170pwkkbyM8kNBKnKUvNzhOEo0lt1xHHPeBpmEHrMdkWiIYpoOVt5GFhgK4"
    "L8Ojx9M3gUThpARO2oTWAo9j9OLxKQAkaAQaC0ADoneLQ8+vvwOB4OXnn735o+obvupfM/OQcpQEQU0D+WQ2JwEAiPkrkM6OIIW/VAAA"
    "AAA=")
VERSION = b"\0\1\0\0"
BROKEN_LAYOUT = VERSION + b"\xff" * 6 + bytes(8)     # every part of it starts past its end
BAD_KERN = VERSION + bytes(8)


def tables(font):
    found = {}
    for at in range(12, 12 + 16 * int.from_bytes(font[4:6], "big"), 16):
        offset, length = struct.unpack(">II", font[at + 8:at + 16])
        found[font[at:at + 4]] = font[offset:offset + length]
    return found


with open(SAMPLE, "rb") as sample:
    TABLES = tables(sample.read())


def ttf(changes=None):
    """The sample font with some tables changed or left out."""
    content = {tag: data for tag, data in sorted({**TABLES, **(changes or {})}.items()) if data is not None}
    directory, body, first = b"", b"", 12 + 16 * len(content)
    for tag, data in content.items():
        directory += tag + struct.pack(">III", 0, first + len(body), len(data))
        body += data + bytes(-len(data) % 4)
    return VERSION + struct.pack(">HHHH", len(content), 128, 3, 16 * len(content) - 128) + directory + body


def woff(font, damaged=None):
    """The same font as a .woff file, with one table that cannot be unpacked if asked."""
    content = tables(font)
    directory, body, first = b"", b"", 44 + 20 * len(content)
    for tag, data in content.items():
        packed = b"junk" if tag == damaged else data
        directory += tag + struct.pack(">IIII", first + len(body), len(packed), len(data), 0)
        body += packed + bytes(-len(packed) % 4)
    size = 12 + sum(16 + len(data) + -len(data) % 4 for data in content.values())
    return (b"wOFF" + VERSION + struct.pack(">IHHIHH", first + len(body), len(content), 0, size, 1, 0) + bytes(20)
            + directory + body)


class WebSafe(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = tmp.name

    def request(self, data, name="font.ttf"):
        path, out = os.path.join(self.tmp, name), tempfile.mkdtemp(dir=self.tmp)
        with open(path, "wb") as f:
            f.write(data)
        return {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
            "capability": "font.validate.web-safe@1", "settings": {}, "output_dir": out,
            "inputs": {"font": {"path": path, "format": "ttf"}}}}

    def check(self, data, name="font.ttf"):
        request = self.request(data, name)
        proc = subprocess.run([sys.executable, "-I", "-X", "utf8", ADAPTER], input=json.dumps(request) + "\n",
                              capture_output=True, text=True, encoding="utf-8")
        response = json.loads(proc.stdout)
        self.assertNotIn("error", response)
        output = response["result"]["outputs"]["report"]
        self.assertEqual(os.listdir(request["params"]["output_dir"]), ["report.json"])
        with open(output["path"], encoding="utf-8") as f:
            report = json.load(f)
        self.assertEqual(output["props"], {"accepted": report["accepted"]})
        return report

    def test_good_fonts_are_accepted(self):
        for data, name in ((ttf(), "font.ttf"), (woff(ttf()), "font.woff"), (WOFF2, "font.woff2"),
                           (CFF_WOFF2, "cff.woff2"), (ttf(), "\u0641\u0648\u0646\u0679 1.ttf")):
            self.assertEqual(self.check(data, name), {
                "accepted": True, "summary": "Chrome, Edge and Firefox should load this font.",
                "problems": [], "warnings": []}, name)

    def test_a_refused_font_names_the_table(self):
        post = b"\0\2\0\0" + TABLES[b"post"][4:32] + struct.pack(">H", 3) + bytes(6)      # 3 names, for more glyphs
        report = self.check(ttf({b"post": post}))
        self.assertFalse(report["accepted"])
        self.assertEqual(report["summary"],
                         "At least one of Chrome, Edge and Firefox would refuse this font. "
                         "The problem is its post table.")
        self.assertEqual(report["problems"], [
            {"table": "post", "message": "Bad number of glyphs: 3", "count": 1},
            {"table": "post", "message": "Failed to parse table", "count": 1}])
        self.assertEqual(self.check(ttf({b"cvt ": b"\0"}))["problems"][0]["table"], "cvt")
        self.assertEqual(self.check(ttf({b"OS/2": None}))["problems"],
                         [{"table": "OS/2", "message": "missing required table", "count": 1}])

    def test_a_refused_font_keeps_its_warnings_apart(self):
        font = ttf({b"cmap": VERSION + bytes(8)})
        report = self.check(font[:6] + bytes(2) + font[8:])      # a wrong searchRange
        self.assertEqual([entry["table"] for entry in report["problems"]], ["cmap", "cmap"])
        self.assertEqual(report["warnings"],
                         [{"table": None, "message": "bad table directory searchRange", "count": 1}])

    def test_files_that_browsers_do_not_load_are_refused(self):
        bitmaps = {b"glyf": None, b"loca": None, b"CBDT": VERSION, b"CBLC": VERSION}
        for data, reason in ((b"", "file less than 4 bytes"), (b"not a font", "invalid sfntVersion: 1852797984"),
                             (ttf()[:3000], None), (WOFF2[:-40], None),
                             (b"ttcf" + VERSION, "font collections"), (b"wOF2ttcf" + bytes(40), "font collections"),
                             (ttf(bitmaps), "only bitmap pictures")):
            with self.subTest(data[:8], reason=reason):
                report = self.check(data)
                self.assertFalse(report["accepted"])
                self.assertEqual(len(report["problems"]), 1, report)
                if reason:
                    self.assertIsNone(report["problems"][0]["table"])
                    self.assertIn(reason, report["problems"][0]["message"])
                    self.assertTrue(report["summary"].endswith(f"The reason: {report['problems'][0]['message']}."))
        self.assertEqual(self.check(ttf({b"A\n\xe9:": b""}))["problems"][0]["message"], "zero-length table")

    def test_a_broken_table_that_browsers_do_not_check_is_a_warning(self):
        for table in (b"GDEF", b"GPOS", b"GSUB"):
            font = ttf({table: BROKEN_LAYOUT})
            for data in (font, woff(font)):
                with self.subTest(table, start=data[:4]):
                    report = self.check(data)
                    self.assertTrue(report["accepted"])
                    self.assertIn(f"its {table.decode()} table is broken", report["summary"])
                    self.assertEqual(report["problems"], [])
                    self.assertEqual([(entry["table"], entry["count"]) for entry in report["warnings"]],
                                     [(table.decode(), 1)] * 2)
            self.assertFalse(self.check(woff(ttf({table: BROKEN_LAYOUT, b"kern": BAD_KERN}), table))["accepted"])
        self.assertFalse(self.check(ttf({b"GSUB": b""}))["accepted"])

    def test_the_tables_after_a_broken_one_are_still_checked(self):
        for table in (b"GDEF", b"GPOS", b"GSUB"):
            font = ttf({b"kern": BAD_KERN, table: BROKEN_LAYOUT, b"vhea": VERSION})
            for data in (font, woff(font)):
                with self.subTest(table, start=data[:4]):
                    report = self.check(data)
                    self.assertFalse(report["accepted"])
                    self.assertTrue(report["summary"].endswith("The problem is its vhea table."), report)
                    self.assertEqual({entry["table"] for entry in report["problems"]}, {"vhea"})
                    self.assertEqual([(entry["table"], entry["count"]) for entry in report["warnings"]],
                                     [("kern", 1), ("kern", 1), (table.decode(), 1), (table.decode(), 1)])

    def test_a_woff2_file_with_a_broken_layout_table_is_accepted(self):
        report = self.check(BROKEN_WOFF2)
        self.assertTrue(report["accepted"])
        self.assertEqual([entry["table"] for entry in report["warnings"]], ["GSUB", "GSUB"])

    def test_a_table_left_out_is_a_warning(self):
        report = self.check(ttf({b"kern": BAD_KERN, b"LTSH": BAD_KERN}))
        self.assertTrue(report["accepted"])
        self.assertEqual(report["warnings"], [
            {"table": "LTSH", "message": "Unsupported version: 1", "count": 1},
            {"table": "LTSH", "message": "Table discarded", "count": 1},
            {"table": "kern", "message": "Unsupported table version: 1", "count": 1},
            {"table": "kern", "message": "Table discarded", "count": 1}])

    def test_the_same_message_for_many_glyphs_is_listed_once(self):
        glyf = bytearray(TABLES[b"glyf"])
        starts = struct.unpack(f">{len(TABLES[b'loca']) // 2}H", TABLES[b"loca"])
        drawn = [2 * start for start, end in zip(starts, starts[1:]) if end > start]
        for start in drawn:
            glyf[start + 6:start + 8] = glyf[start + 2:start + 4]       # no width, so every point is outside
        report = self.check(ttf({b"glyf": bytes(glyf)}))
        self.assertTrue(report["accepted"], report)
        self.assertEqual(len(report["warnings"]), 1)
        self.assertIn("Glyph bbox was incorrect", report["warnings"][0]["message"])
        self.assertEqual(report["warnings"][0]["count"], len(drawn))

    def test_the_same_font_gives_the_same_report(self):
        data = ttf({b"GSUB": BROKEN_LAYOUT})
        self.assertEqual(self.check(data), self.check(data))

    def test_a_check_that_did_not_finish_is_an_error(self):
        request = self.request(ttf())
        for code, stderr in ((-6, "terminate called"), (1, "Failed to open: font"), (3221225477, "")):
            done = subprocess.CompletedProcess([], code, "", stderr)
            printed = io.StringIO()
            with mock.patch.object(adapter.ots, "sanitize", return_value=done), \
                    mock.patch.object(sys, "stdin", [json.dumps(request)]), contextlib.redirect_stdout(printed):
                adapter.main()
            error = json.loads(printed.getvalue())["error"]
            self.assertEqual(error["data"]["code"], "provider.failed")
            self.assertIn(f"(exit {code})", error["message"])
            self.assertEqual(os.listdir(request["params"]["output_dir"]), [])


if __name__ == "__main__":
    unittest.main()
