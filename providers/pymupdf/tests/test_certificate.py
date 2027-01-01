"""Certificate provider tests.

    .cw/envs/pymupdf/bin/python -I providers/pymupdf/tests/test_certificate.py
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

import fitz
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
ADAPTER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "adapter.py")


class CertificateTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def call(self, request):
        line = json.dumps({"jsonrpc": "2.0", "id": 1, **request}) + "\n"
        out = subprocess.run([sys.executable, "-I", "-X", "utf8", ADAPTER], input=line,
                             capture_output=True, text=True, encoding="utf-8").stdout
        return json.loads(out.splitlines()[0])

    def spec(self, **fields):
        path = os.path.join(self.tmp, "cert.json")
        data = {
            "name": "Ada Lovelace",
            "title": "Certificate of Completion",
            "line": "finished the workshop",
            "date": "29 December 2026",
            "issuer": "North Studio",
            "footer": "CreativeWorkshop",
        }
        data.update(fields)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(data, fh)
        return path

    def logo(self):
        path = os.path.join(self.tmp, "logo.png")
        Image.new("RGB", (80, 80), (138, 90, 43)).save(path)
        return path

    def run_cert(self, path, logo=None, **settings):
        out_dir = tempfile.mkdtemp(dir=self.tmp)
        inputs = {"spec": {"path": path, "format": "json"}}
        if logo:
            inputs["logo"] = {"path": logo, "format": "png"}
        return self.call({"method": "invoke", "params": {
            "capability": "document.generate.certificate@1",
            "inputs": inputs,
            "settings": settings,
            "output_dir": out_dir,
        }})

    def document(self, **settings):
        resp = self.run_cert(self.spec(), **settings)
        self.assertIn("result", resp, resp)
        return resp["result"]["outputs"]["document"]

    def page(self, path):
        doc = fitz.open(path)
        self.addCleanup(doc.close)
        return doc[0]

    def test_null_fields_are_treated_as_missing(self):
        self.assertIn("error", self.run_cert(self.spec(name=None)))
        response = self.run_cert(self.spec(date=None, issuer=None))
        page = self.page(response["result"]["outputs"]["document"]["path"])
        self.assertIn("Ada Lovelace", page.get_text())
        self.assertNotIn("None", page.get_text())

    def test_writes_name_title_and_line_on_one_page(self):
        out = self.document()
        page = self.page(out["path"])
        text = page.get_text()
        self.assertEqual(out["props"]["pages"], 1)
        self.assertIn("Ada Lovelace", text)
        self.assertIn("Certificate of Completion", text)
        self.assertIn("finished the workshop", text)
        self.assertIn("This certifies that", text)

    def test_landscape_a4_page_size(self):
        page = self.page(self.document()["path"])
        self.assertAlmostEqual(page.rect.width, 842, delta=1)
        self.assertAlmostEqual(page.rect.height, 595, delta=1)

    def test_portrait_letter_swaps_the_page_sides(self):
        out = self.document(paper="letter", orientation="portrait")
        page = self.page(out["path"])
        self.assertAlmostEqual(page.rect.width, 612, delta=1)
        self.assertAlmostEqual(page.rect.height, 792, delta=1)
        self.assertEqual(out["props"]["orientation"], "portrait")

    def test_date_issuer_footer_and_signature_labels_are_on_the_page(self):
        text = self.page(self.document(sign_left="Mentor", sign_right="Dean")["path"]).get_text()
        self.assertIn("29 December 2026", text)
        self.assertIn("North Studio", text)
        self.assertIn("CreativeWorkshop", text)
        self.assertIn("Mentor", text)
        self.assertIn("Dean", text)

    def test_name_sits_near_the_middle_of_the_page(self):
        page = self.page(self.document()["path"])
        boxes = page.search_for("Ada Lovelace")
        self.assertTrue(boxes)
        box = boxes[0]
        self.assertGreater(box.y0, page.rect.height * 0.25)
        self.assertLess(box.y1, page.rect.height * 0.75)
        self.assertGreater(box.x0, 80)
        self.assertLess(box.x1, page.rect.width - 80)

    def test_logo_is_embedded_when_supplied(self):
        resp = self.run_cert(self.spec(), logo=self.logo())
        self.assertIn("result", resp, resp)
        page = self.page(resp["result"]["outputs"]["document"]["path"])
        self.assertGreaterEqual(len(page.get_images()), 1)
        self.assertIn("Ada Lovelace", page.get_text())

    def test_border_styles_still_keep_the_wording(self):
        for border in ("classic", "double", "ornate", "plain"):
            with self.subTest(border=border):
                out = self.document(border=border)
                self.assertEqual(out["props"]["border"], border)
                self.assertIn("Ada Lovelace", self.page(out["path"]).get_text())

    def test_rejects_missing_name_and_bad_settings(self):
        missing = self.run_cert(self.spec(name=""))
        self.assertIn("error", missing)
        for settings in ({"paper": "tabloid"}, {"orientation": "diagonal"}, {"border": "sparkle"}):
            with self.subTest(settings=settings):
                resp = self.run_cert(self.spec(), **settings)
                self.assertIn("error", resp)

    def test_long_and_cjk_names_survive_on_portrait_a4(self):
        for name in ("Alexandra Elizabeth Montgomery Santiago Ramirez Chen", "Évora 李明", "Ёлка", "AΩ"):
            with self.subTest(name=name):
                resp = self.run_cert(self.spec(name=name), paper="a4", orientation="portrait")
                self.assertIn("result", resp, resp)
                text = self.page(resp["result"]["outputs"]["document"]["path"]).get_text()
                compact = "".join(text.split())
                self.assertIn("".join(name.split()), compact)
                for ch in name:
                    if not ch.isspace():
                        self.assertIn(ch, text)
                self.assertNotIn("??", text)

    def test_is_deterministic(self):
        first = self.document(border="ornate")["path"]
        second = self.document(border="ornate")["path"]
        with open(first, "rb") as fa, open(second, "rb") as fb:
            self.assertEqual(fa.read(), fb.read())


if __name__ == "__main__":
    unittest.main()
