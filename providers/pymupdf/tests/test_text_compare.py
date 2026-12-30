"""Word-by-word comparison of two PDF versions: run by test_adapter.py inside the tool's own environment."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unicodedata
import unittest

import fitz

ADAPTER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "adapter.py")

CONTRACT = ("This agreement is made between Aster Ltd and Birch Ltd.\n\n"
            "The supplier delivers the goods within thirty days of the order.\n\n"
            "Either party may end this agreement with written notice.")


class TextCompareTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def pdf(self, name, *pages, width=595, footer=False, size=12, **save):
        path = os.path.join(self.tmp, name)
        with fitz.open() as document:
            for number, text in enumerate(pages, 1):
                page = document.new_page(width=width, height=842)
                self.assertGreaterEqual(page.insert_textbox(fitz.Rect(50, 80, width - 50, 760), text, fontsize=size), 0)
                if footer:
                    page.insert_text((50, 820), f"Draft {name} page {number}", fontsize=8)
            document.save(path, **save)
        return path

    def run_on(self, first, second, **settings):
        out = tempfile.mkdtemp(dir=self.tmp)
        inputs = {"document": {"path": first}}
        if second:
            inputs["revised"] = {"path": second}
        request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
            "capability": "document.compare.text@1", "settings": settings, "output_dir": out, "inputs": inputs}}
        reply = json.loads(subprocess.run([sys.executable, "-I", "-X", "utf8", ADAPTER],
                                          input=json.dumps(request) + "\n", capture_output=True, text=True,
                                          encoding="utf-8").stdout)
        if "error" in reply:
            return reply["error"]["message"]
        outputs = reply["result"]["outputs"]
        with open(outputs["report"]["path"], encoding="utf-8") as f:
            report = json.load(f)
        with fitz.open(outputs["document"]["path"]) as document:
            text = " ".join(" ".join(page.get_text() for page in document).split())
        return report, text, outputs["document"]["path"]

    def changes(self, first, second, **settings):
        report = self.run_on(first, second, **settings)[0]
        return [(c["type"], c["old"], c["new"]) for c in report["changes"]]

    def test_reports_each_replaced_added_and_removed_word(self):
        old = self.pdf("a.pdf", CONTRACT)
        new = self.pdf("b.pdf", CONTRACT.replace("thirty", "sixty").replace("written notice", "one month written"))
        report, text, _ = self.run_on(old, new)
        self.assertEqual([(c["type"], c["old"], c["new"]) for c in report["changes"]],
                         [("replaced", "thirty", "sixty"), ("replaced", "written notice.", "one month written.")])
        self.assertEqual((report["changes"][0]["old_page"], report["changes"][0]["new_page"]), (1, 1))
        for word in ("thirty", "sixty", "month"):
            self.assertIn(word, text)
        self.assertNotIn("Aster", text)                       # an unchanged paragraph is left out
        self.assertIn("Aster", self.run_on(old, new, show="all")[1])

    def test_removed_words_are_struck_through_and_added_ones_underlined(self):
        _, _, path = self.run_on(self.pdf("a.pdf", "Pay within thirty days."), self.pdf("b.pdf", "Pay within sixty days."))
        with fitz.open(path) as document:
            colours = {span["text"].strip(): span["color"] for block in document[0].get_text("dict")["blocks"]
                       for line in block.get("lines", []) for span in line["spans"]}
            self.assertEqual(colours["thirty"], 0xB00020)
            self.assertEqual(colours["sixty"], 0x0B6B2F)
            self.assertGreaterEqual(len(document[0].get_drawings()), 2)      # the strike and the underline

    def test_reflowed_pages_are_not_changes(self):
        words = " ".join(f"word{n}" for n in range(600))
        cut = words.index("word300")
        wide = self.pdf("wide.pdf", words, size=8)
        narrow = self.pdf("narrow.pdf", words[:cut], words[cut:], width=400, size=10)
        self.assertEqual(self.changes(wide, narrow), [])
        self.assertIn("No differences in wording", unicodedata.normalize("NFKC", self.run_on(wide, narrow)[1]))

    def test_case_and_running_footers_can_be_ignored(self):
        old = self.pdf("a.pdf", "Deliver the goods.", footer=True)
        new = self.pdf("b.pdf", "Deliver The goods.", footer=True)
        self.assertEqual(len(self.changes(old, new)), 2)
        self.assertEqual(self.changes(old, new, ignore_case=True, ignore_margin=15), [])

    def test_joined_letters_are_not_a_change(self):
        joined = os.path.join(self.tmp, "joined.pdf")
        writer = fitz.DocumentWriter(joined)
        device = writer.begin_page(fitz.paper_rect("a4"))
        story = fitz.Story("<p>The office offers a fine staff.</p>")
        story.place(fitz.Rect(50, 50, 500, 500))
        story.draw(device)
        writer.end_page()
        writer.close()
        with fitz.open(joined) as document:
            self.assertIn("\ufb00", document[0].get_text("text", flags=fitz.TEXT_PRESERVE_LIGATURES))
        self.assertEqual(self.changes(joined, self.pdf("plain.pdf", "The office offers a fine staff.")), [])

    def test_words_broken_across_lines_are_not_a_change(self):
        broken = self.pdf("a.pdf", "Ask for infor-\nmation about the well-\nknown offer and the infor\u00ad\nmation desk.")
        whole = self.pdf("b.pdf", "Ask for information about the well-known offer and the information desk.")
        self.assertEqual(self.changes(broken, whole), [])
        self.assertEqual(self.changes(self.pdf("c.pdf", "You may re-sign."), self.pdf("d.pdf", "You may resign.")),
                         [("replaced", "re-sign.", "resign.")])

    def test_words_broken_across_pages_are_not_a_change(self):
        broken = self.pdf("a.pdf", "Ask for infor-", "mation about the well-", "known offer.")
        whole = self.pdf("b.pdf", "Ask for information about the well-known offer.")
        self.assertEqual(self.changes(broken, whole), [])

    def test_removed_words_stay_with_their_own_paragraph(self):
        first, middle, last = "Alpha stays here.", "Buyer pays the fee.", "Omega closes it."
        def pdf(name, *paragraphs):
            path = os.path.join(self.tmp, name)
            with fitz.open() as document:
                page = document.new_page()
                for n, text in enumerate(paragraphs):
                    page.insert_text((50, 80 + 60 * n), text, fontsize=12)
                document.save(path)
            return path

        old = pdf("a.pdf", first, middle, last)
        gone = self.run_on(old, pdf("b.pdf", first, last))[1]
        self.assertNotIn("Alpha", gone)
        self.assertIn("removed from page 1 Buyer pays the fee.", gone)
        swapped = self.run_on(old, pdf("c.pdf", first, "Seller pays the fee.", last))[1]
        self.assertNotIn("Alpha", swapped)
        self.assertIn("Buyer Seller pays the fee.", swapped)

    def test_long_words_are_shown_whole(self):
        address = "https://example.com/" + "abcdefghij" * 18
        old = self.pdf("a.pdf", "See " + address[:40])
        path = os.path.join(self.tmp, "long.pdf")
        with fitz.open() as document:
            document.new_page(width=1200).insert_text((20, 80), "See " + address, fontsize=10)
            document.save(path)
        text = self.run_on(old, path)[1]
        self.assertIn(address, text.replace(" ", ""))

    def test_chinese_that_only_wraps_differently_is_not_a_change(self):
        def pdf(name, *lines):
            path = os.path.join(self.tmp, name)
            with fitz.open() as document:
                page = document.new_page()
                page.insert_textbox(fitz.Rect(50, 50, 500, 400), "\n".join(lines), fontsize=12, fontname="china-s")
                document.save(path)
            return path

        old = pdf("a.pdf", "\u672c\u5408\u540c\u81ea\u7b7e\u5b57\u4e4b\u65e5\u8d77\u751f\u6548")
        new = pdf("b.pdf", "\u672c\u5408\u540c\u81ea\u7b7e", "\u5b57\u4e4b\u65e5\u8d77\u751f\u6548")
        self.assertEqual(self.changes(old, new), [])
        later = pdf("c.pdf", "\u672c\u5408\u540c\u81ea\u7b7e\u5b57\u4e4b\u6708\u8d77\u751f\u6548")
        self.assertEqual(self.changes(old, later), [("replaced", "\u65e5", "\u6708")])

    def test_markup_and_other_scripts_stay_text(self):
        old = self.pdf("a.pdf", "Terms <b> & conditions")
        new = self.pdf("b.pdf", "Terms <i> & conditions")
        self.assertEqual(self.changes(old, new), [("replaced", "<b>", "<i>")])
        self.assertIn("<i>", self.run_on(old, new)[1])

    def test_the_same_request_gives_the_same_bytes(self):
        old, new = self.pdf("a.pdf", "one two"), self.pdf("b.pdf", "one three")
        files = []
        for _ in range(2):
            with open(self.run_on(old, new)[2], "rb") as f:
                files.append(f.read())
        self.assertEqual(*files)

    def test_refuses_what_it_cannot_compare(self):
        words = self.pdf("a.pdf", "Some words.")
        self.assertIn("revised", self.run_on(words, None))
        self.assertIn("no text", self.run_on(words, self.pdf("empty.pdf", "")))
        locked = self.pdf("locked.pdf", "Some words.", encryption=fitz.PDF_ENCRYPT_AES_256, user_pw="a", owner_pw="b")
        self.assertIn("password", self.run_on(words, locked).lower())
