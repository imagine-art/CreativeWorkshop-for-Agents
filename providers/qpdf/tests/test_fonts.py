"""document.extract.fonts: names, pages and whether the file carries each font."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

import pikepdf

HERE = os.path.dirname(os.path.abspath(__file__))
ADAPTER = os.path.join(os.path.dirname(HERE), "src", "adapter.py")


class FontListTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def report(self, change):
        source = os.path.join(self.tmp, "source.pdf")
        pdf = pikepdf.new()
        pdf.add_blank_page()
        pdf.add_blank_page()
        change(pdf)
        pdf.save(source)
        request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
            "capability": "document.extract.fonts@1", "settings": {},
            "inputs": {"document": {"path": source, "format": "pdf"}}, "output_dir": self.tmp}}
        out = subprocess.run([sys.executable, "-I", "-X", "utf8", ADAPTER], input=json.dumps(request) + "\n",
                             capture_output=True, text=True, encoding="utf-8").stdout
        with open(json.loads(out)["result"]["outputs"]["fonts"]["path"], encoding="utf-8") as f:
            return json.load(f)

    @staticmethod
    def font(pdf, name, embedded=False):
        entry = pikepdf.Dictionary(Type=pikepdf.Name.Font, Subtype=pikepdf.Name.TrueType,
                                   BaseFont=pikepdf.Name("/" + name))
        if embedded:
            entry.FontDescriptor = pikepdf.Dictionary(FontFile2=pdf.make_stream(b"font"))
        return pdf.make_indirect(entry)

    @staticmethod
    def use(obj, **fonts):
        obj.Resources = pikepdf.Dictionary(Font=pikepdf.Dictionary(**fonts))

    def test_lists_pages_embedding_and_subsets(self):
        def change(pdf):
            plain, carried = self.font(pdf, "Arial"), self.font(pdf, "ABCDEF+Lora", embedded=True)
            self.use(pdf.pages[0].obj, F1=plain, F2=carried)
            self.use(pdf.pages[1].obj, F1=plain)

        report = self.report(change)
        self.assertEqual(report["not_embedded"], ["Arial"])
        self.assertEqual(report["fonts"], [
            {"name": "Arial", "type": "TrueType", "embedded": False, "subset": False, "pages": [1, 2]},
            {"name": "Lora", "type": "TrueType", "embedded": True, "subset": True, "pages": [1]}])

    def test_finds_fonts_inside_forms(self):
        def change(pdf):
            form = pdf.make_stream(b"", Type=pikepdf.Name.XObject, Subtype=pikepdf.Name.Form, BBox=[0, 0, 1, 1])
            self.use(form, F1=self.font(pdf, "Courier"))
            pdf.pages[1].obj.Resources = pikepdf.Dictionary(XObject=pikepdf.Dictionary(Fm=form))

        self.assertEqual([(f["name"], f["pages"]) for f in self.report(change)["fonts"]], [("Courier", [2])])

    def test_reads_the_inner_font_of_a_composite_font(self):
        def change(pdf):
            inner = pikepdf.Dictionary(Type=pikepdf.Name.Font, Subtype=pikepdf.Name.CIDFontType2,
                                       FontDescriptor=pikepdf.Dictionary(FontFile2=pdf.make_stream(b"font")))
            outer = pikepdf.Dictionary(Type=pikepdf.Name.Font, Subtype=pikepdf.Name.Type0,
                                       BaseFont=pikepdf.Name("/Noto"), DescendantFonts=pikepdf.Array([inner]))
            self.use(pdf.pages[0].obj, F1=outer)

        font = self.report(change)["fonts"][0]
        self.assertEqual((font["type"], font["embedded"]), ("Type0 (CIDFontType2)", True))

    def test_a_pdf_without_text_has_no_fonts(self):
        self.assertEqual(self.report(lambda pdf: None), {"font_count": 0, "not_embedded": [], "fonts": []})


if __name__ == "__main__":
    unittest.main()
