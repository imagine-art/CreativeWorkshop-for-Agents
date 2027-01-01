"""Word counts of texts and of a PDF written here.

    .cw/envs/pypdfium2/bin/python -I providers/pypdfium2/tests/test_word_count.py
"""
import json
import os
import subprocess
import sys
import tempfile
import unittest

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
sys.path.insert(0, SRC)
from word_count import count  # noqa: E402


def pdf_bytes(*pages):
    """A small PDF with one line of plain English on each page; an empty string makes a page without text."""
    objects = ["<</Type/Catalog/Pages 2 0 R>>", None, "<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>"]
    kids = []
    for line in pages:
        stream = f"BT /F1 12 Tf 20 100 Td ({line}) Tj ET" if line else ""
        objects.append(f"<</Length {len(stream)}>>stream\n{stream}\nendstream")
        objects.append(f"<</Type/Page/Parent 2 0 R/MediaBox[0 0 600 200]/Resources<</Font<</F1 3 0 R>>>>/Contents {len(objects)} 0 R>>")
        kids.append(f"{len(objects)} 0 R")
    objects[1] = f"<</Type/Pages/Kids[{' '.join(kids)}]/Count {len(kids)}>>"
    out, places = b"%PDF-1.7\n", []
    for number, body in enumerate(objects, 1):
        places.append(len(out))
        out += f"{number} 0 obj{body}endobj\n".encode()
    table = f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n" + "".join(f"{p:010} 00000 n \n" for p in places)
    return out + f"{table}trailer<</Size {len(objects) + 1}/Root 1 0 R>>\nstartxref\n{len(out)}\n%%EOF".encode()


class CountTests(unittest.TestCase):
    def test_words_characters_and_punctuation(self):
        self.assertEqual(count("Hello,  world -- it's 2.5 kg."), (5, 28, 23))
        self.assertEqual(count("an exam-\nple of this")[0], 4)
        self.assertEqual(count(""), (0, 0, 0))

    def test_punctuation_and_windows_line_breaks(self):
        self.assertEqual(count("・")[0], 0)
        self.assertEqual(count("トム・ハンクス")[0], 6)
        self.assertEqual(count("an exam-\r\nple"), count("an example"))

    def test_languages(self):
        self.assertEqual(count("آپ کیسے ہیں؟")[0], 3)
        self.assertEqual(count("我喜欢茶。")[0], 4)
        self.assertEqual(count("I like 寿司 a lot")[0], 6)

    def run_tool(self, **settings):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        path = os.path.join(folder.name, "in.pdf")
        with open(path, "wb") as stream:
            stream.write(pdf_bytes("one two three four", "", "five six"))
        request = {"jsonrpc": "2.0", "id": 0, "method": "invoke", "params": {
            "capability": "document.analyze.word-count@1", "settings": settings,
            "inputs": {"document": {"path": path}}, "output_dir": folder.name}}
        done = subprocess.run([sys.executable, "-I", "-X", "utf8", os.path.join(SRC, "adapter.py")],
                              input=json.dumps(request) + "\n", capture_output=True, text=True, encoding="utf-8")
        output = json.loads(done.stdout)["result"]["outputs"]["report"]
        with open(output["path"], encoding="utf-8") as stream:
            return json.load(stream)

    def test_a_pdf_page_by_page(self):
        found = self.run_tool(words_per_minute=60, spoken_words_per_minute=50)
        self.assertEqual((found["words"], found["pages"], found["pages_without_text"]), (6, 3, [2]))
        self.assertEqual([page["words"] for page in found["per_page"]], [4, 0, 2])
        self.assertEqual((found["reading_minutes"], found["speaking_minutes"]), (0.1, 0.1))

    def test_chosen_pages(self):
        found = self.run_tool(pages="3")
        self.assertEqual((found["words"], found["per_page"][0]["page"]), (2, 3))


if __name__ == "__main__":
    unittest.main()
