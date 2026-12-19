import hashlib
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import adapter  # noqa: E402


class TestFiletypePyAdapter(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.png = os.path.join(self.tmp.name, "mislabeled.bin")
        with open(self.png, "wb") as f:
            f.write(b"\x89PNG\r\n\x1a\n" + b"\x00" * 32)

    def tearDown(self):
        self.tmp.cleanup()

    def test_text_signatures_follow_the_outer_document(self):
        for sample, expected in (
            ("<html><body><svg/></body></html>", "html"),
            ('\ufeff{"icon":"<svg/>"}', "json"),
            ('<?xml version="1.0"?><svg/>', "svg"),
            ("x" * 4095 + "☃", "txt"),
        ):
            with open(self.png, "w", encoding="utf-8") as f:
                f.write(sample)
            self.assertEqual(adapter._probe_file_type(self.png)["extension"], expected)

    def test_probe_and_checksum(self):
        out_dir = os.path.join(self.tmp.name, "out")
        os.makedirs(out_dir)

        r1 = adapter.invoke({
            "capability": "media.probe.file-type@1",
            "inputs": {"file": {"path": self.png, "format": "bin"}},
            "settings": {},
            "output_dir": out_dir,
        })
        with open(r1["outputs"]["info"]["path"], encoding="utf-8") as f:
            info = json.load(f)
        self.assertEqual(info["extension"], "png")
        self.assertEqual(info["mime"], "image/png")

        with open(self.png, "rb") as f:
            want_sha = hashlib.sha256(f.read()).hexdigest()
        r2 = adapter.invoke({
            "capability": "media.hash.checksum@1",
            "inputs": {"file": {"path": self.png, "format": "bin"}},
            "settings": {"algorithm": "all", "expected": want_sha},
            "output_dir": out_dir,
        })
        with open(r2["outputs"]["checksums"]["path"], encoding="utf-8") as f:
            ck = json.load(f)
        self.assertTrue(ck["verified"])
        self.assertEqual(ck["matched_algorithm"], "sha256")


if __name__ == "__main__":
    unittest.main()
