"""Bookmarks of PDFs made here.

    .cw/envs/qpdf/bin/python -I providers/qpdf/tests/test_bookmarks.py
"""
import csv
import json
import os
import subprocess
import sys
import tempfile
import unittest

import pikepdf
from pikepdf import Array, Dictionary, Name, OutlineItem, String

ADAPTER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "adapter.py")


class BookmarkTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name

    def pdf(self, fill, pages=3):
        path = os.path.join(self.folder, "in.pdf")
        with pikepdf.new() as pdf:
            for _ in range(pages):
                pdf.add_blank_page(page_size=(200, 200))
            fill(pdf)
            pdf.save(path)
        return path

    def chain(self, pdf, *entries):
        """An outline written by hand, for destinations pikepdf's helper does not write."""
        items = [pdf.make_indirect(Dictionary(Title=String(title), **extra)) for title, extra in entries]
        for one, other in zip(items, items[1:]):
            one.Next = other
        pdf.Root.Outlines = pdf.make_indirect(Dictionary(Type=Name.Outlines, First=items[0], Last=items[-1]))
        return items

    def run_tool(self, path, **settings):
        request = {"jsonrpc": "2.0", "id": 0, "method": "invoke", "params": {
            "capability": "document.extract.bookmarks@1", "settings": settings,
            "inputs": {"document": {"path": path}}, "output_dir": self.folder}}
        done = subprocess.run([sys.executable, "-I", "-X", "utf8", ADAPTER], input=json.dumps(request) + "\n",
                              capture_output=True, text=True, encoding="utf-8")
        return json.loads(done.stdout)["result"]["outputs"]["bookmarks"]

    def report(self, path, **settings):
        with open(self.run_tool(path, **settings)["path"], encoding="utf-8") as stream:
            return json.load(stream)

    def nested(self, pdf):
        with pdf.open_outline() as outline:
            chapter = OutlineItem("Kapitel Ä", 0)
            chapter.children.append(OutlineItem("Section", 1))
            outline.root.extend([chapter, OutlineItem("اردو باب", 2)])

    def test_titles_levels_and_pages_in_reading_order(self):
        found = self.report(self.pdf(self.nested))
        self.assertEqual([(e["title"], e["level"], e["page"]) for e in found["bookmarks"]],
                         [("Kapitel Ä", 1, 1), ("Section", 2, 2), ("اردو باب", 1, 3)])
        self.assertEqual((found["count"], found["broken"]), (3, 0))
        self.assertEqual(self.report(self.pdf(self.nested), max_level=1)["count"], 2)

    def test_named_destinations_links_and_broken_entries(self):
        def fill(pdf):
            target = Array([pdf.pages[2].obj, Name.Fit])
            pdf.Root.Dests = pdf.make_indirect(Dictionary({"/old": target}))
            tree = pikepdf.NameTree.new(pdf)
            tree["new"] = Dictionary(D=Array([pdf.pages[1].obj, Name.Fit]))
            pdf.Root.Names = Dictionary(Dests=tree.obj)
            self.chain(pdf, ("Old name", {"Dest": Name("/old")}),
                       ("New name", {"A": Dictionary(S=Name.GoTo, D=String("new"))}),
                       ("Web", {"A": Dictionary(S=Name.URI, URI=String("https://example.org/"))}),
                       ("Nowhere", {"Dest": String("missing")}))
        found = self.report(self.pdf(fill))
        self.assertEqual([e["page"] for e in found["bookmarks"]], [3, 2, None, None])
        self.assertEqual(found["bookmarks"][2]["url"], "https://example.org/")
        self.assertEqual(found["broken"], 1)

    def test_the_pdfs_own_page_numbers(self):
        def fill(pdf):
            pdf.Root.PageLabels = Dictionary(Nums=Array([0, Dictionary(S=Name("/r")), 1, Dictionary(S=Name.D)]))
            self.nested(pdf)
        self.assertEqual([e["label"] for e in self.report(self.pdf(fill))["bookmarks"]], ["i", "1", "2"])

    def test_an_outline_that_loops_ends(self):
        def fill(pdf):
            items = self.chain(pdf, ("One", {}), ("Two", {}))
            items[1].Next = items[0]
            items[1].First = items[0]
        self.assertEqual(self.report(self.pdf(fill))["count"], 2)

    def test_csv_is_safe_to_open_and_no_bookmarks_is_fine(self):
        path = self.pdf(lambda pdf: self.chain(pdf, ('=HYPERLINK("x")', {}), ("Two,\nlines", {})))
        with open(self.run_tool(path, format="csv")["path"], encoding="utf-8", newline="") as stream:
            rows = list(csv.reader(stream))
        self.assertEqual(rows[0], ["level", "title", "page", "label", "url"])
        self.assertEqual([row[1] for row in rows[1:]], ['\'=HYPERLINK("x")', "Two, lines"])
        self.assertEqual(self.report(self.pdf(lambda pdf: None))["bookmarks"], [])


if __name__ == "__main__":
    unittest.main()
