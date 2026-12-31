"""Tests for document.pdf.table-of-contents."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

import fitz

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
ADAPTER = os.path.join(SRC, "adapter.py")


class PdfTableOfContentsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_listed_numbers_are_the_page_labels(self):
        path = self._make_pdf("labelled.pdf", 4, toc=[[1, "Preface", 2], [1, "Start", 3]])
        labelled = os.path.join(self.tmp, "numbered.pdf")
        with fitz.open(path) as doc:
            doc.set_page_labels([{"startpage": 0, "style": "r", "firstpagenum": 1},
                                 {"startpage": 2, "style": "D", "firstpagenum": 1}])
            doc.save(labelled)
        out = self.invoke(labelled)["result"]["outputs"]["document"]["path"]
        with fitz.open(out) as result:
            words = result[0].get_text().split()
            self.assertIn("ii", words)
            self.assertIn("1", words)
            self.assertEqual([page.get_label() for page in result], ["toc-i", "i", "ii", "1", "2"])

    def labelled_with(self, prefix):
        """A two-page PDF whose label prefix is written as this PDF string."""
        path = self._make_pdf("prefix.pdf", 2, toc=[[1, "Start", 2]])
        target = os.path.join(self.tmp, "prefixed.pdf")
        with fitz.open(path) as doc:
            doc.xref_set_key(doc.pdf_catalog(), "PageLabels", f"<</Nums[0<</P {prefix}/S/D>>]>>")
            doc.save(target)
        return target

    def test_label_prefixes_are_kept_and_shown_as_text(self):
        for prefix, label in ((r"(Part A\(ii\)-)", "Part A(ii)-2"), ("<FEFF7AE0>", "\u7ae02")):
            out = self.invoke(self.labelled_with(prefix))["result"]["outputs"]["document"]["path"]
            with fitz.open(out) as result:
                text = result[0].get_text()
                self.assertIn(label, text)
                self.assertNotIn("\\", text)
                self.assertIn("toc-", result.xref_object(result.pdf_catalog(), compressed=True)
                              + result[0].get_label())
                kept = result.xref_get_key(result.pdf_catalog(), "PageLabels")[1]
                self.assertIn(prefix.strip("<>()")[:4], kept)

    def test_page_labels_win_over_page_offset(self):
        source = self.labelled_with("(p-)")
        for offset in (True, False):
            out = self.invoke(source, {"page_offset": offset})["result"]["outputs"]["document"]["path"]
            with fitz.open(out) as result:
                self.assertIn("p-2", result[0].get_text().split())

    def _make_pdf(self, name, num_pages, toc=None):
        path = os.path.join(self.tmp, name)
        doc = fitz.open()
        for i in range(1, num_pages + 1):
            page = doc.new_page(width=595, height=842)
            page.insert_text((72, 90), f"Chapter {i} Heading", fontsize=18)
            page.insert_text((72, 130), f"Body text for page {i}.", fontsize=11)
        if toc:
            doc.set_toc(toc)
        doc.save(path)
        doc.close()
        return path

    def invoke(self, pdf_path, settings=None):
        out_dir = tempfile.mkdtemp(dir=self.tmp)
        req = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "invoke",
            "params": {
                "capability": "document.pdf.table-of-contents@1",
                "settings": settings or {},
                "inputs": {"document": {"path": pdf_path, "format": "pdf"}},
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
        return json.loads(proc.stdout.splitlines()[0])

    def test_bookmarked_pdf_gets_clickable_toc_and_shifted_bookmarks(self):
        toc = [[1, "Introduction", 1], [2, "Background", 2], [3, "Deep Note", 2], [1, "Results", 3]]
        src = self._make_pdf("book.pdf", 3, toc=toc)
        reply = self.invoke(src, {"title": "Contents", "max_depth": 2})
        self.assertIn("result", reply, reply)
        out = reply["result"]["outputs"]["document"]
        self.assertEqual(out["props"]["pages"], 4)
        self.assertEqual(out["props"]["toc_pages"], 1)
        self.assertEqual(out["props"]["entries"], 3)
        self.assertEqual(out["props"]["source"], "bookmarks")

        doc = fitz.open(out["path"])
        try:
            text = doc[0].get_text()
            self.assertIn("Contents", text)
            self.assertIn("Introduction", text)
            self.assertIn("Background", text)
            self.assertIn("Results", text)
            self.assertNotIn("Deep Note", text)
            links = doc[0].get_links()
            self.assertEqual(len(links), 3)
            # Original page 1 is now zero-based page 1 (2nd page), page 3 is zero-based page 3
            self.assertEqual([lnk["page"] for lnk in links], [1, 2, 3])
            outline = doc.get_toc()
            self.assertEqual(outline[0][1], "Contents")
            self.assertEqual(outline[1][2], 2)
        finally:
            doc.close()

    def test_unbookmarked_pdf_falls_back_to_headings(self):
        src = self._make_pdf("plain.pdf", 2, toc=None)
        reply = self.invoke(src)
        self.assertIn("result", reply, reply)
        out = reply["result"]["outputs"]["document"]
        self.assertEqual(out["props"]["source"], "headings")
        self.assertEqual(out["props"]["entries"], 2)
        self.assertEqual(out["props"]["pages"], 3)

    def test_many_entries_paginate_across_multiple_toc_pages(self):
        toc = [[1, f"Section {i}", (i % 5) + 1] for i in range(1, 65)]
        src = self._make_pdf("long.pdf", 5, toc=toc)
        reply = self.invoke(src, {"font_size": 12.0})
        self.assertIn("result", reply, reply)
        props = reply["result"]["outputs"]["document"]["props"]
        self.assertGreaterEqual(props["toc_pages"], 2)
        self.assertEqual(props["pages"], 5 + props["toc_pages"])

    def test_page_offset_false_keeps_original_numbers(self):
        src = self._make_pdf("offset.pdf", 2, toc=[[1, "Alpha", 1]])
        reply = self.invoke(src, {"page_offset": False, "dot_leaders": False})
        self.assertIn("result", reply, reply)
        doc = fitz.open(reply["result"]["outputs"]["document"]["path"])
        try:
            text = doc[0].get_text()
            self.assertIn("Alpha", text)
            self.assertIn("1", text)
        finally:
            doc.close()

    def test_invalid_max_depth_returns_error(self):
        src = self._make_pdf("bad.pdf", 1, toc=[[1, "One", 1]])
        reply = self.invoke(src, {"max_depth": 9})
        self.assertIn("error", reply)
