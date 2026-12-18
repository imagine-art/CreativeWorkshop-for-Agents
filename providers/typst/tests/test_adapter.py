"""Provider tests for Typst adapter."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

ADAPTER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "adapter.py")


class TypstTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.txt = os.path.join(self.tmp, "note.txt")
        with open(self.txt, "w", encoding="utf-8") as f:
            f.write("= Hello\n\nTypeset cleanly into PDF.\n")
        self.data = os.path.join(self.tmp, "data.json")
        with open(self.data, "w", encoding="utf-8") as f:
            json.dump({"title": "Invoice #42", "client": "Studio ] @name", "total": "$500"}, f)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def call(self, *requests):
        lines = "".join(json.dumps({"jsonrpc": "2.0", "id": i, **r}) + "\n" for i, r in enumerate(requests))
        env = {**os.environ, "PYTHONUTF8": "1"}
        out = subprocess.run([sys.executable, "-I", "-X", "utf8", ADAPTER], input=lines, capture_output=True, text=True,
                             encoding="utf-8", env=env).stdout
        return [json.loads(line) for line in out.splitlines()]

    def test_typeset_and_from_template(self):
        pdf1 = self.call({"method": "invoke", "params": {
            "capability": "document.generate.typeset@1", "settings": {"margin_mm": 20, "paper": "a4"},
            "inputs": {"text": {"path": self.txt, "format": "txt"}}, "output_dir": self.tmp,
        }})[0]["result"]["outputs"]["document"]
        with open(pdf1["path"], "rb") as f:
            self.assertTrue(f.read(5).startswith(b"%PDF-"))

        pdf2 = self.call({"method": "invoke", "params": {
            "capability": "document.generate.from-template@1", "settings": {"layout": "report", "title": "Report"},
            "inputs": {"data": {"path": self.data, "format": "json"}}, "output_dir": self.tmp,
        }})[0]["result"]["outputs"]["document"]
        with open(pdf2["path"], "rb") as f:
            self.assertTrue(f.read(5).startswith(b"%PDF-"))


if __name__ == "__main__":
    unittest.main()
