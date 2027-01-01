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

    def test_unparseable_uri_does_not_hide_other_links(self):
        urls = ["https://one.example/path", "https://[company/", "https://[::1]/docs"]
        with fitz.open() as doc:
            page = doc.new_page()
            for i, uri in enumerate(urls):
                page.insert_link({"kind": fitz.LINK_URI, "from": fitz.Rect(10, 20 + i * 40, 120, 40 + i * 40),
                                  "uri": uri})
            doc.save(self.pdf_path)
        out = self._invoke({"kind": "all"})["result"]["outputs"]["links"]
        with open(out["path"], encoding="utf-8") as f:
            report = json.load(f)
        self.assertEqual([item["uri"] for item in report["links"]], urls)
        self.assertEqual(report["external_count"], 3)
        self.assertEqual(report["unique_domains"], ["one.example", "[::1]"])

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

    def test_visible_text_is_found_on_rotated_pages(self):
        with fitz.open() as doc:
            for angle in (0, 90, 180, 270):
                page = doc.new_page(width=400, height=500)
                page.insert_text((50, 70), f"Turn {angle}")
                page.insert_link({"kind": fitz.LINK_URI, "from": fitz.Rect(45, 55, 180, 80), "uri": "https://imagine.art"})
                page.set_rotation(angle)
            doc.save(self.pdf_path)
        with open(self._invoke()["result"]["outputs"]["links"]["path"], encoding="utf-8") as f:
            links = json.load(f)["links"]
        self.assertEqual([item["anchor_text"] for item in links], ["Turn 0", "Turn 90", "Turn 180", "Turn 270"])

    def test_page_one_of_each_file_is_a_distinct_target(self):
        with fitz.open() as doc:
            page = doc.new_page()
            page.insert_link({"kind": fitz.LINK_GOTO, "from": fitz.Rect(10, 10, 90, 30), "page": 0})
            for y, name in enumerate(("a.pdf", "b.pdf", "a.pdf"), start=1):
                page.insert_link({"kind": fitz.LINK_GOTOR, "from": fitz.Rect(10, 40 * y, 90, 40 * y + 20),
                                  "file": name, "page": 0, "to": fitz.Point(0, 0)})
            doc.save(self.pdf_path)
        out = self._invoke({"deduplicate": True})["result"]["outputs"]["links"]
        with open(out["path"], encoding="utf-8") as f:
            links = json.load(f)["links"]
        self.assertEqual([(item.get("file"), item["target_page"]) for item in links], [(None, 1), ("a.pdf", 1), ("b.pdf", 1)])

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
