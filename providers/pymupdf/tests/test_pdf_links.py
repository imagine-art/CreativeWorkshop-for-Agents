"""Unit tests for document.extract.links."""
import json
import os
import subprocess
import sys
import tempfile
import unittest

import fitz

ADAPTER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "adapter.py")


class PdfLinksTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.pdf_path = os.path.join(self.tmp.name, "linked.pdf")
        doc = fitz.open()
        doc.new_page(width=400, height=400)
        doc.new_page(width=400, height=400)
        doc[0].insert_text((50, 70), "Visit ImagineArt")
        doc[0].insert_link({"kind": fitz.LINK_URI, "from": fitz.Rect(45, 55, 180, 80), "uri": "https://imagine.art/docs"})
        doc[0].insert_text((50, 120), "Go to page two")
        doc[0].insert_link({"kind": fitz.LINK_GOTO, "from": fitz.Rect(45, 105, 180, 130), "page": 1})
        doc[1].insert_text((50, 70), "Duplicate link")
        doc[1].insert_link({"kind": fitz.LINK_URI, "from": fitz.Rect(45, 55, 180, 80), "uri": "https://imagine.art/docs"})
        doc.save(self.pdf_path)
        doc.close()

    def tearDown(self):
        self.tmp.cleanup()

    def _invoke(self, settings=None):
        req = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "invoke",
            "params": {
                "capability": "document.extract.links@1",
                "inputs": {"document": {"path": self.pdf_path, "format": "pdf"}},
                "settings": settings or {},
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

    def test_extracts_all_links_and_anchor_text(self):
        resp = self._invoke({"kind": "all", "include_anchor_text": True})
        out = resp["result"]["outputs"]["links"]
        self.assertEqual(out["props"]["link_count"], 3)
        self.assertEqual(out["props"]["external_count"], 2)
        self.assertEqual(out["props"]["internal_count"], 1)
        self.assertEqual(out["props"]["unique_domains"], ["imagine.art"])
        with open(out["path"], encoding="utf-8") as f:
            report = json.load(f)
        self.assertIn("ImagineArt", report["links"][0]["anchor_text"])
        self.assertEqual(report["links"][1]["target_page"], 2)

    def test_filter_and_deduplicate(self):
        resp = self._invoke({"kind": "external", "deduplicate": True})
        self.assertEqual(resp["result"]["outputs"]["links"]["props"]["link_count"], 1)

    def test_anchor_text_leaves_out_the_next_line(self):
        doc = fitz.open()
        doc.new_page(width=400, height=400)
        for i, word in enumerate(("First line", "Second line", "Third line")):
            doc[0].insert_text((50, 50 + 12 * i), word)
        for i in range(3):
            doc[0].insert_link({"kind": fitz.LINK_URI, "from": fitz.Rect(48, 39 + 12 * i, 120, 53 + 12 * i),
                                "uri": f"https://example.com/{i}"})
        doc.save(self.pdf_path)
        doc.close()
        out = self._invoke()["result"]["outputs"]["links"]
        with open(out["path"], encoding="utf-8") as f:
            texts = [link["anchor_text"] for link in json.load(f)["links"]]
        self.assertEqual(texts, ["First line", "Second line", "Third line"])


if __name__ == "__main__":
    unittest.main()
