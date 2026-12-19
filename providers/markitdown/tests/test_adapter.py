import csv
import json
import os
import sys
import tempfile
import unittest

import openpyxl

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import adapter  # noqa: E402


class TestMarkitdownAdapter(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.xlsx = os.path.join(self.tmp.name, "data.xlsx")
        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = "Items"
        ws.append(["Name", "Cost"])
        ws.append(["Banner", 25])
        ws.append(["Icon", 5])
        wb.save(self.xlsx)

        self.html = os.path.join(self.tmp.name, "page.html")
        with open(self.html, "w", encoding="utf-8") as f:
            f.write("<html><body><h1>Hello</h1><p>World</p></body></html>")

    def tearDown(self):
        self.tmp.cleanup()

    def test_extract_markdown_and_office_conversions(self):
        out_dir = os.path.join(self.tmp.name, "out")
        os.makedirs(out_dir)

        r_md = adapter.invoke({
            "capability": "document.extract.markdown@1",
            "inputs": {"document": {"path": self.html, "format": "html"}},
            "settings": {},
            "output_dir": out_dir,
        })
        with open(r_md["outputs"]["document"]["path"], encoding="utf-8") as f:
            md_text = f.read()
        self.assertIn("Hello", md_text)

        r_csv = adapter.invoke({
            "capability": "document.convert.office-format@1",
            "inputs": {"document": {"path": self.xlsx, "format": "xlsx"}},
            "settings": {"to": "csv"},
            "output_dir": out_dir,
        })
        csv_path = r_csv["outputs"]["document"]["path"]
        with open(csv_path, encoding="utf-8") as f:
            rows = list(csv.reader(f))
        self.assertEqual(rows[0], ["Name", "Cost"])
        self.assertEqual(rows[1][0], "Banner")

        r_xlsx = adapter.invoke({
            "capability": "document.convert.office-format@1",
            "inputs": {"document": {"path": csv_path, "format": "csv"}},
            "settings": {"to": "xlsx"},
            "output_dir": out_dir,
        })
        self.assertTrue(os.path.isfile(r_xlsx["outputs"]["document"]["path"]))

        r_json = adapter.invoke({
            "capability": "document.convert.office-format@1",
            "inputs": {"document": {"path": self.xlsx, "format": "xlsx"}},
            "settings": {"to": "json"},
            "output_dir": out_dir,
        })
        with open(r_json["outputs"]["document"]["path"], encoding="utf-8") as f:
            parsed = json.load(f)
        self.assertEqual(len(parsed["rows"]), 2)


if __name__ == "__main__":
    unittest.main()
