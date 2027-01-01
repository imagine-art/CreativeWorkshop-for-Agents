"""A document turned into a PDF keeps the pictures and style sheets saved next to it.

    .venv/bin/python -m unittest tests.test_linked_documents -v
"""
import base64
import os
import shutil
import tempfile
import unittest

from tests.test_architecture import FIXTURE, system_with

PDF = "document.convert.html-to-pdf"
MARKDOWN = "document.convert.markdown-to-pdf"


class LinkedFiles(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = os.path.join(os.path.realpath(folder.name), "doc")
        os.makedirs(os.path.join(self.folder, "images"))
        shutil.copy(FIXTURE, os.path.join(self.folder, "images", "my photo.png"))
        shutil.copy(FIXTURE, os.path.join(self.folder, "pic.png"))
        shutil.copy(FIXTURE, os.path.join(self.folder, "..", "outside.png"))
        self.system = system_with(state_dir=os.path.join(folder.name, "state"))
        self.pipeline = self.system["pipeline"]

    def write(self, name, text, encoding="utf-8"):
        path = os.path.join(self.folder, name)
        with open(path, "w", encoding=encoding, newline="") as f:
            f.write(text)
        return path

    def embed(self, text, encoding="utf-8"):
        """The page the renderer would get, or None when nothing changes."""
        embed = type(self.pipeline)._with_linked_files.__globals__["_embed_page_files"]
        made = embed(self.write("page.html", text, encoding), self.folder, encoding)
        return None if made is None else made.decode(encoding)

    def pictures(self, result):
        with open(result["output"]["path"], "rb") as f:
            return f.read().count(b"/Subtype /Image")

    def test_html_gets_its_picture_and_style_sheet(self):
        self.write("look.css", "h1 { color: red }")
        page = self.write("report.html", '<link rel="stylesheet" href="look.css"><h1>Hi</h1><img src="pic.png">')
        self.assertGreater(self.pictures(self.pipeline.run(PDF, [page])[0]), 0)

    def test_markdown_gets_a_picture_from_a_folder_below(self):
        page = self.write("report.md", "# Hi\n\n![photo](images/my%20photo.png)\n")
        self.assertGreater(self.pictures(self.pipeline.run(MARKDOWN, [page])[0]), 0)

    def test_an_edited_picture_is_not_served_from_the_cache(self):
        page = self.write("report.html", '<img src="pic.png">')
        self.pipeline.run(PDF, [page])
        self.assertTrue(self.pipeline.run(PDF, [page])[0]["steps"][0]["cached"])
        self.assertTrue(self.pipeline.plan(PDF, [page])["steps"][0]["cached"])
        with open(os.path.join(self.folder, "pic.png"), "ab") as f:
            f.write(b"changed")
        self.assertFalse(self.pipeline.plan(PDF, [page])["steps"][0]["cached"])
        self.assertFalse(self.pipeline.run(PDF, [page])[0]["steps"][0]["cached"])

    def test_nothing_outside_the_folder_is_read(self):
        outside = os.path.abspath(os.path.join(self.folder, "..", "outside.png"))
        links = ["../outside.png", "%2e%2e/outside.png", "images/../../outside.png", outside, "/" + outside,
                 "file://" + outside, "https://example.com/pic.png", "//example.com/pic.png", "missing.png"]
        try:
            os.symlink(outside, os.path.join(self.folder, "link.png"))
            links.append("link.png")
        except (OSError, NotImplementedError):
            pass
        for link in links:
            with self.subTest(link=link):
                self.assertIsNone(self.embed(f'<img src="{link}">'))

    def test_a_page_that_links_outside_is_still_refused(self):
        page = self.write("report.html", '<img src="../outside.png">')
        with self.assertRaises(RuntimeError) as caught:
            self.pipeline.run(PDF, [page])
        self.assertIn("outside.png", caught.exception.error["message"])

    def test_only_pictures_and_self_contained_style_sheets_are_read(self):
        self.write("notes.txt", "private")
        self.write("fake.png", "private")
        self.write("imports.css", "@import 'other.css';")
        self.write("fetches.css", "body { background: url(pic.png) }")
        self.write("secret.env", "KEY=1")
        for tag in ('<img src="notes.txt">', '<img src="fake.png">', '<link rel="stylesheet" href="imports.css">',
                    '<link rel="stylesheet" href="fetches.css">', '<link rel="stylesheet" href="secret.env">',
                    '<link rel="icon" href="pic.png">', '<a href="pic.png">link</a>'):
            with self.subTest(tag=tag):
                self.assertIsNone(self.embed(tag))

    def test_only_the_links_change(self):
        start = '<p title="a > b">Caf\u00e9 \u00c5 src="pic.png"</p>\r\n<!-- <img src="pic.png"> -->\r\n' \
                '<script>"<img src=pic.png>"</script>\r\n<IMG data-src="x.png" alt=\'\u00e9\'\r\n SRC='
        made = self.embed(start + "pic.png >\r\nafter")
        with open(FIXTURE, "rb") as f:
            picture = base64.b64encode(f.read()).decode()
        self.assertEqual(made, f'{start}"data:image/png;base64,{picture}" >\r\nafter')

    def test_names_in_other_encodings(self):
        shutil.copy(FIXTURE, os.path.join(self.folder, "caf\u00e9.png"))
        for encoding in ("utf-8", "cp1252"):
            with self.subTest(encoding=encoding):
                self.assertIn("data:image/png", self.embed('<img src="caf\u00e9.png">', encoding))

    def test_names_written_as_html_entities(self):
        shutil.copy(FIXTURE, os.path.join(self.folder, "caf\u00e9.png"))
        shutil.copy(FIXTURE, os.path.join(self.folder, "\u56fe.png"))
        for link in ("caf&eacute;.png", "caf&#233;.png", "&#x56fe;.png"):
            with self.subTest(link=link):
                self.assertIn("data:image/png", self.embed(f'<img src="{link}">') or "")

    def test_a_page_with_a_base_address_is_left_alone(self):
        self.assertIsNone(self.embed('<base href="https://example.com/"><img src="pic.png">'))


if __name__ == "__main__":
    unittest.main()
