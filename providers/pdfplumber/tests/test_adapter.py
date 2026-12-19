"""Provider tests for pdfplumber adapter."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
ADAPTER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "adapter.py")
TABLE_PDF = os.path.join(ROOT, "conformance", "fixtures", "document", "table.pdf")


class PdfplumberTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def call(self, *requests):
        lines = "".join(json.dumps({"jsonrpc": "2.0", "id": i, **r}) + "\n" for i, r in enumerate(requests))
        env = {**os.environ, "PYTHONUTF8": "1"}
        out = subprocess.run([sys.executable, "-I", "-X", "utf8", ADAPTER], input=lines, capture_output=True,
                             text=True, encoding="utf-8", env=env).stdout
        return [json.loads(line) for line in out.splitlines()]

    def test_rejects_empty_page_in_nonempty_selection(self):
        response = self.call({"method": "invoke", "params": {
            "capability": "document.extract.tables@1", "settings": {"pages": "1,,1"},
            "inputs": {"document": {"path": TABLE_PDF}}, "output_dir": self.tmp,
        }})[0]
        self.assertIn("empty page", response["error"]["message"])

    def test_extracts_tables_as_json_and_csv(self):
        res_json = self.call({"method": "invoke", "params": {
            "capability": "document.extract.tables@1", "settings": {"format": "json", "pages": ""},
            "inputs": {"document": {"path": TABLE_PDF, "format": "pdf"}}, "output_dir": tempfile.mkdtemp(dir=self.tmp),
        }})[0]["result"]["outputs"]["tables"]
        self.assertGreaterEqual(res_json["props"]["table_count"], 1)
        with open(res_json["path"], encoding="utf-8") as f:
            data = json.load(f)
        self.assertIn("Blur", json.dumps(data))

        res_csv = self.call({"method": "invoke", "params": {
            "capability": "document.extract.tables@1", "settings": {"format": "csv", "pages": "1"},
            "inputs": {"document": {"path": TABLE_PDF, "format": "pdf"}}, "output_dir": tempfile.mkdtemp(dir=self.tmp),
        }})[0]["result"]["outputs"]["tables"]
        self.assertEqual(res_csv["format"], "csv")
        with open(res_csv["path"], encoding="utf-8") as f:
            self.assertIn("Blur", f.read())


if __name__ == "__main__":
    unittest.main()
