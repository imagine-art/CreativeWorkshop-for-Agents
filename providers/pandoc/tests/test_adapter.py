"""Provider tests for Pandoc adapter."""
import base64
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile
from xml.etree import ElementTree

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
ADAPTER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "adapter.py")
SAMPLE_MD = os.path.join(ROOT, "conformance", "fixtures", "document", "sample.md")


class AdapterCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def call(self, *requests, adapter=ADAPTER):
        bin_dir = os.path.join(os.path.dirname(os.path.dirname(sys.executable)), "bin")
        env = {**os.environ, "CW_BIN_DIR": bin_dir}
        lines = "".join(json.dumps({"jsonrpc": "2.0", "id": i, **r}) + "\n" for i, r in enumerate(requests))
        out = subprocess.run([sys.executable, "-I", "-X", "utf8", adapter], input=lines, capture_output=True, text=True,
                             encoding="utf-8", env=env).stdout
        return [json.loads(line) for line in out.splitlines()]


class PandocTests(AdapterCase):
    def test_markdown_to_html_and_docx(self):
        html = self.call({"method": "invoke", "params": {
            "capability": "document.convert.markup@1", "settings": {"format": "html", "standalone": True},
            "inputs": {"document": {"path": SAMPLE_MD, "format": "md"}}, "output_dir": self.tmp,
        }})[0]["result"]["outputs"]["document"]
        with open(html["path"], encoding="utf-8") as f:
            self.assertIn("CreativeWorkshop Sample", f.read())

        docx = self.call({"method": "invoke", "params": {
            "capability": "document.convert.markup@1", "settings": {"format": "docx", "standalone": True},
            "inputs": {"document": {"path": SAMPLE_MD, "format": "md"}}, "output_dir": self.tmp,
        }})[0]["result"]["outputs"]["document"]
        self.assertGreater(os.path.getsize(docx["path"]), 1000)

    def test_works_from_a_folder_with_letters_outside_english(self):
        # On Windows the home folder carries the person's name, and CreativeWorkshop is installed inside it.
        for name in ("Jos\u00e9", "\u0645\u062d\u0645\u062f \u0639\u0644\u06cc"):
            home = os.path.join(self.tmp, name)
            shutil.copytree(os.path.dirname(ADAPTER), os.path.join(home, "src"))
            source = shutil.copy(SAMPLE_MD, os.path.join(home, name + ".md"))
            for fmt in ("html", "docx"):
                with self.subTest(folder=name, format=fmt):
                    def convert(path, folder, adapter):
                        os.makedirs(folder, exist_ok=True)
                        reply = self.call({"method": "invoke", "params": {
                            "capability": "document.convert.markup@1", "settings": {"format": fmt},
                            "inputs": {"document": {"path": path, "format": "md"}}, "output_dir": folder,
                        }}, adapter=adapter)[0]
                        self.assertNotIn("error", reply)
                        path = reply["result"]["outputs"]["document"]["path"]
                        if fmt == "docx":
                            with zipfile.ZipFile(path) as package:
                                return package.read("word/document.xml")
                        with open(path, "rb") as f:
                            return f.read()
                    self.assertEqual(convert(source, os.path.join(home, "out"), os.path.join(home, "src", "adapter.py")),
                                     convert(SAMPLE_MD, os.path.join(self.tmp, "out"), ADAPTER))

    def test_markdown_of_a_web_page_leaves_out_browser_settings(self):
        source = os.path.join(self.tmp, "page.html")
        with open(source, "w", encoding="utf-8") as f:
            f.write('<html><head><meta name="viewport" content="width=device-width"><meta name="generator" content="x">'
                    '<meta name="Generator" content="Word"><meta name="VIEWPORT" content="scale=1">'
                    '<meta name="author" content="Sara"><title>My page</title></head><body><p>Text</p></body></html>')
        made = self.call({"method": "invoke", "params": {
            "capability": "document.convert.markup@1", "settings": {"format": "md"},
            "inputs": {"document": {"path": source, "format": "html"}}, "output_dir": self.tmp,
        }})[0]["result"]["outputs"]["document"]
        with open(made["path"], encoding="utf-8") as f:
            text = f.read()
        self.assertIn("title: My page", text)
        self.assertIn("author: Sara", text)
        self.assertNotIn("viewport", text.lower())
        self.assertNotIn("generator", text.lower())

    def test_html_uses_the_title_of_the_document(self):
        for front, title in (("---\ntitle: Annual report\n---\n\n", "Annual report"), ("", "Document")):
            source = os.path.join(self.tmp, "report.md")
            with open(source, "w", encoding="utf-8") as f:
                f.write(front + "Hello\n")
            html = self.call({"method": "invoke", "params": {
                "capability": "document.convert.markup@1", "settings": {"format": "html"},
                "inputs": {"document": {"path": source, "format": "md"}}, "output_dir": self.tmp,
            }})[0]["result"]["outputs"]["document"]
            with open(html["path"], encoding="utf-8") as f:
                self.assertIn(f"<title>{title}</title>", f.read())

    def test_docx_pictures_are_embedded_in_html(self):
        svg = b'<svg xmlns="http://www.w3.org/2000/svg" width="8" height="8"><rect width="8" height="8"/></svg>'
        picture = "data:image/svg+xml;base64," + base64.b64encode(svg).decode()
        source = os.path.join(self.tmp, "picture.md")
        with open(source, "w", encoding="utf-8") as f:
            f.write(f"![dot]({picture})\n")

        def convert(path, fmt):
            return self.call({"method": "invoke", "params": {
                "capability": "document.convert.markup@1", "settings": {"format": fmt, "standalone": True},
                "inputs": {"document": {"path": path, "format": "md"}}, "output_dir": self.tmp,
            }})[0]["result"]["outputs"]["document"]["path"]

        with open(convert(convert(source, "docx"), "html"), encoding="utf-8") as f:
            self.assertIn('src="data:image/', f.read())

    def markdown(self, text, fmt, back="html"):
        """The text converted to a format, and that result converted back so that it can be read."""
        source = os.path.join(self.tmp, "source.md")
        with open(source, "w", encoding="utf-8") as f:
            f.write(text)
        for target in filter(None, (fmt, back)):
            answer = self.call({"method": "invoke", "params": {
                "capability": "document.convert.markup@1", "settings": {"format": target, "standalone": False},
                "inputs": {"document": {"path": source, "format": "md"}}, "output_dir": self.tmp}})[0]
            self.assertIn("result", answer, answer)
            source = answer["result"]["outputs"]["document"]["path"]
        with open(source, encoding="utf-8") as f:
            return " ".join(f.read().split())

    def test_html_tags_in_markdown_keep_their_meaning(self):
        dot = ("data:image/png;base64,"
               "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==")
        text = (f'H<sub>2</sub>O <b>bold *both*</b> one<br>two <a href="https://e.com">site</a>\n\n'
                f'<p align="center"><img src="{dot}" alt="a > b" width="50"></p>\n\n'
                '<h2 align="center">Head *line*</h2>\n\n'
                '<table>\n<tr><th>A</th></tr>\n<tr><td>\n\n- **item**\n\n</td></tr>\n</table>\n\n'
                '<ul><li>one<ul><li>inner</li></ul></li></ul>\n\n<pre><code>x  y</code></pre>\n')
        for fmt in ("docx", "odt"):
            html = self.markdown(text, fmt)
            for part in ("<sub>2</sub>", "one<br /> two", 'href="https://e.com"', "data:image/png", "<table", "<li>"):
                self.assertIn(part, html, (fmt, part))
            self.assertRegex(html, r"<h2[^>]*>(<span[^>]*></span>)?Head <em>line</em></h2>")
            self.assertRegex(html, r"<strong>bold <em>both</em></strong>|<strong>bold </strong><em><strong>both")
            self.assertEqual(html.count("<ul>"), 3)
            self.assertNotIn("cwkept", html)

    def test_loose_or_unknown_tags_never_cost_text(self):
        text = ("a </b> b <b>c\n\n<table>\n\nd\n\n<!-- note -->\n\n5 < 6 > 3 cwkept1 <span>e</span> `<br>` f\n\n"
                "</ul>\n\ng <code>h_i <b>j</b></code> <b title='</b>'>k</b>\n")
        for fmt in ("docx", "odt", "rtf", "tex"):
            out = self.markdown(text, fmt, None if fmt == "tex" else "md")
            for word in "abcdefgk":
                self.assertRegex(out, rf"\b{word}\b", fmt)
            self.assertRegex(out.replace("\\", ""), r"h_i ?j", fmt)
            self.assertIn("cwkept1", out)

    def test_html_tags_stay_as_written_where_html_is_allowed(self):
        text = "H<sub>2</sub>O<br>x\n\n<div align=\"center\">\n\ny\n\n</div>\n"
        self.assertIn("H<sub>2</sub>O<br>x", self.markdown(text, "md", None))
        self.assertIn("H<sub>2</sub>O<br>x", self.markdown(text, "html", None))

    def test_code_keeps_what_is_more_than_text(self):
        text = "<code>[Foo](https://e.com)</code> <tt>f()[^1] $x^2$</tt> <code>a <b>b</b></code>\n\n[^1]: The note.\n"
        tex = self.markdown(text, "tex", None)
        for part in (r"\href{https://e.com}{\texttt{Foo}}", r"\footnote{The note.}", r"\(x^2\)", r"\texttt{a\ b}"):
            self.assertIn(part, tex)
        self.assertIn(r"<code>C:\Users\bob</code>", self.markdown("<code>C:\\Users\\bob</code>\n", "docx"))

    def test_headings_and_code_blocks_written_over_several_lines(self):
        html = self.markdown('<h1 align="center">\n\nMy *Project*\n\n</h1>\n\n<h3>\n<p>\nThird\n</p>\n</h3>\n\n<h2>\n\n- item\n\n</h2>\n\n'
                             "<pre>\nsrc/\n  main.py &amp; <b>b</b>\n</pre>\n", "docx")
        self.assertRegex(html, r"<h1[^>]*>My <em>Project</em></h1>")
        self.assertRegex(html, r"<h3[^>]*>Third</h3>")
        self.assertNotIn("<h2", html)
        self.assertIn("item", html)
        self.assertIn("<pre><code>src/ main.py &amp; b", html)

    def test_text_in_a_place_html_does_not_allow_is_kept(self):
        text = "<dl>\n<dt>A</dt>\n<dd>one</dd>\n\nbetween\n\n<dt>B</dt>\n<dd>two</dd>\n</dl>\n"
        out = self.markdown(text, "docx", "md")
        for word in ("A", "one", "between", "B", "two"):
            self.assertIn(word, out)

    def test_html_too_broken_to_read_is_left_as_it_was(self):
        out = self.markdown("<dl>\n\n<pre>\none\n<pre>\n\ntwo\n\n</pre>\n</pre>\nthree\n<pre>four</pre>\n\n</dl>\n", "docx", "md")
        self.assertIn("two", out)
        self.assertIn("three", out)

    def test_an_embedded_page_is_left_out_and_never_opened(self):
        page = os.path.join(self.tmp, "page.html").replace(os.sep, "/")
        with open(page, "w", encoding="utf-8") as f:
            f.write("<p>TOP-SECRET</p>")
        for src in (page, "file://" + page, "http://127.0.0.1:9/x"):
            frame = f'<iframe src="{src}"></iframe><pre><ifr<iframe>ame src="{src}"></ifr<iframe>ame></pre>'
            out = self.markdown(f"<table><tr><td>{frame} kept</td></tr></table>\n\n<b>{frame}</b>\n\n{frame}\n", "docx")
            self.assertIn("kept", out)
            self.assertNotIn("SECRET", out)

    def test_backslashes_are_text_unless_the_result_is_latex(self):
        text = "Open C:\\Users\\bob\\new and \\d+ now.\n\n\\Server first\n\n\\newpage\n\nLast\n"
        for fmt, back in (("html", None), ("docx", "html"), ("odt", "html"), ("epub", "html")):
            out = self.markdown(text, fmt, back)
            for part in (r"Open C:\Users\bob\new and \d+ now.", r"\Server first", "Last"):
                self.assertIn(part, out, fmt)
            self.assertNotIn("newpage", out)
        self.assertIn(r"\textbf{x} \newpage", self.markdown("\\textbf{x}\n\n\\newpage\n", "tex", None))

    def test_formulas_written_for_github(self):
        text = "so $`a^2`$ and $b^2$\n\n```math\nc^2\n```\n\n```python\nd\n```\n"
        tex = self.markdown(text, "tex", None)
        for part in (r"\(a^2\)", r"\(b^2\)", r"\[c^2\]"):
            self.assertIn(part, tex)
        # LaTeX stops at an empty line in a formula
        self.assertIn(r"\[a + b\]", self.markdown("```math\na\n\n+ b\n```\n", "tex", None))
        self.assertIn(r"\label{eq}", self.markdown("``` {.math #eq}\na\n```\n", "tex", None))
        # the Markdown this tool writes can be read again
        self.assertIn(r"\(a^2\)", self.markdown(self.markdown(text, "md", None), "tex", None))

    def test_a_document_cannot_read_other_files(self):
        private = os.path.join(self.tmp, "private.txt").replace(os.sep, "/")
        with open(private, "w", encoding="utf-8") as f:
            f.write("TOP-SECRET")
        photo = os.path.join(self.tmp, "private.svg").replace(os.sep, "/")
        with open(photo, "w", encoding="utf-8") as f:
            f.write('<svg xmlns="http://www.w3.org/2000/svg" width="8" height="8"><desc>TOP-SECRET</desc></svg>')
        for ext, fmt, text in (("rst", "html", f"Title\n\n.. include:: {private}\n"),
                               ("rst", "html", f"Title\n\n.. csv-table:: x\n   :file: {private}\n"),
                               ("tex", "html", f"Title \\input{{{private}}}\n"),
                               ("org", "html", f'Title\n\n#+INCLUDE: "{private}"\n'),
                               ("md", "epub", f"Title\n\n![x]({photo})\n")):
            source, out_dir = os.path.join(self.tmp, f"doc.{ext}"), tempfile.mkdtemp(dir=self.tmp)
            with open(source, "w", encoding="utf-8") as f:
                f.write(text)
            with self.subTest(format=ext, text=text):
                res = self.call({"method": "invoke", "params": {
                    "capability": "document.convert.markup@1", "settings": {"format": fmt},
                    "inputs": {"document": {"path": source, "format": ext}}, "output_dir": out_dir}})[0]
                self.assertIn("error", res)
                self.assertIn("embed", res["error"]["data"]["fix"].lower())
                self.assertNotIn("TOP-SECRET", str(res))
                self.assertNotIn(private, str(res))
                self.assertEqual(os.listdir(out_dir), [])

    def test_missing_image_never_replaces_previous_export(self):
        for ext, text in (("md", "Document\n\n![Flower](missing.png)\n"),
                          ("html", '<p>Document</p><img src="missing.png" alt="Flower">')):
            source = os.path.join(self.tmp, "in." + ext)
            with open(source, "w", encoding="utf-8") as f:
                f.write(text)
            for fmt in ("docx", "odt", "epub", "rtf"):
                with self.subTest(ext=ext, fmt=fmt):
                    out_dir = tempfile.mkdtemp(dir=self.tmp)
                    out_path = os.path.join(out_dir, "document." + fmt)
                    with open(out_path, "wb") as f:
                        f.write(b"previous export")
                    res = self.call({"method": "invoke", "params": {
                        "capability": "document.convert.markup@1", "settings": {"format": fmt},
                        "inputs": {"document": {"path": source, "format": ext}}, "output_dir": out_dir}})[0]
                    self.assertIn("error", res)
                    self.assertIn("embed", res["error"]["data"]["fix"].lower())
                    with open(out_path, "rb") as f:
                        self.assertEqual(f.read(32), b"previous export")
                    self.assertEqual(os.listdir(out_dir), [os.path.basename(out_path)])

    def test_standard_latex_packages_are_not_missing_content(self):
        # Pandoc reports unavailable .sty files at INFO, even for its own standalone output.
        source = os.path.join(self.tmp, "example.tex")
        with open(source, "w", encoding="utf-8") as f:
            f.write(r"\documentclass{article}\usepackage{xcolor}\begin{document}Sample text\end{document}")
        res = self.call({"method": "invoke", "params": {
            "capability": "document.convert.markup@1", "settings": {"format": "html"},
            "inputs": {"document": {"path": source, "format": "tex"}}, "output_dir": self.tmp}})[0]
        with open(res["result"]["outputs"]["document"]["path"], encoding="utf-8") as f:
            self.assertIn("Sample text", f.read())

    def test_link_only_html_keeps_the_reference(self):
        source = os.path.join(self.tmp, "linked.md")
        with open(source, "w", encoding="utf-8") as f:
            f.write("![Figure](figure.png)\n")
        res = self.call({"method": "invoke", "params": {
            "capability": "document.convert.markup@1", "settings": {"format": "html", "standalone": False},
            "inputs": {"document": {"path": source, "format": "md"}}, "output_dir": self.tmp}})[0]
        with open(res["result"]["outputs"]["document"]["path"], encoding="utf-8") as f:
            self.assertIn('src="figure.png"', f.read())


    def convert(self, path, fmt, **settings):
        return self.call({"method": "invoke", "params": {
            "capability": "document.convert.markup@1", "settings": {"format": fmt, **settings},
            "inputs": {"document": {"path": path}}, "output_dir": tempfile.mkdtemp(dir=self.tmp)}})[0]

    def text(self, path, fmt, **settings):
        response = self.convert(path, fmt, **settings)
        self.assertNotIn("error", response, response.get("error"))
        with open(response["result"]["outputs"]["document"]["path"], encoding="utf-8") as f:
            return f.read()

    def test_pictures_inside_a_document_reach_the_text(self):
        picture = ("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==")
        source = os.path.join(self.tmp, "source.md")
        with open(source, "w", encoding="utf-8") as f:
            f.write(f"Before ![dot](data:image/png;base64,{picture}) after\n")
        for kind in ("docx", "odt", "epub", "rtf"):
            packed = self.convert(source, kind)["result"]["outputs"]["document"]["path"]
            for fmt, settings in (("md", {}), ("rst", {}), ("html", {}), ("html", {"standalone": False})):
                with self.subTest(kind=kind, fmt=fmt, **settings):
                    text = self.text(packed, fmt, **settings)
                    self.assertIn("data:image/png;base64," + picture, text)
                    self.assertNotIn("cw-pictures", text)
            with self.subTest(kind=kind, fmt="tex"):
                error = self.convert(packed, "tex")["error"]
                self.assertIn("pictures", error["message"])
                self.assertIn("html", error["data"]["fix"])

    def test_a_document_without_pictures_still_becomes_latex(self):
        packed = self.convert(SAMPLE_MD, "docx")["result"]["outputs"]["document"]["path"]
        self.assertIn("CreativeWorkshop Sample", self.text(packed, "tex"))

    def test_literal_picture_paths_in_text_are_kept(self):
        source = os.path.join(self.tmp, "note.md")
        with open(source, "w", encoding="utf-8") as f:
            f.write("Look in cw-pictures/media/image1.png for a copy.")
        packed = self.convert(source, "docx")["result"]["outputs"]["document"]["path"]
        for fmt in ("tex", "md", "html", "rst"):
            with self.subTest(fmt=fmt):
                self.assertIn("cw-pictures/media/image1.png", self.text(packed, fmt))

    def markdown_to(self, text, fmt="html"):
        path = os.path.join(self.tmp, "notes.md")
        with open(path, "w", encoding="utf-8", newline="") as f:
            f.write(text)
        output = self.call({"method": "invoke", "params": {
            "capability": "document.convert.markup@1", "settings": {"format": fmt, "standalone": False},
            "inputs": {"document": {"path": path}}, "output_dir": self.tmp}})[0]["result"]["outputs"]["document"]
        if fmt == "html":
            with open(output["path"], encoding="utf-8") as f:
                return f.read()
        with zipfile.ZipFile(output["path"]) as package:
            return package.read("word/document.xml" if fmt == "docx" else "content.xml").decode()

    def test_lists_headings_and_quotes_need_no_empty_line_above(self):
        for newline in ("\n", "\r\n"):
            page = self.markdown_to("To buy:\n- tea\n- milk\n# Next\nSteps:\n1. open\n2. pour\n## Then\nHe said\n> hello\n".replace("\n", newline))
            self.assertEqual(re.findall(r"<(ul|ol|li|h1|h2|blockquote)\b", page), ["ul", "li", "li", "h1", "ol", "li", "li", "h2", "blockquote"])
            self.assertLess(page.index("</ul>"), page.index("<h1"))

    def test_first_block_after_metadata_or_reference_definition(self):
        for prefix in ("---\ntitle: A\n---\n", "[tea]: /tea\n"):
            for body, tag in (("- tea\n- milk\n", "<ul>"), ("> quote\n", "<blockquote>")):
                with self.subTest(prefix=prefix, body=body):
                    self.assertIn(tag, self.markdown_to(prefix + body))

    def test_literal_dollars_do_not_hide_lists_or_split_math(self):
        for prefix in ("Price `$$`", "Text\n\n~~~\n$$\n~~~\nPrice", "Price $$"):
            with self.subTest(prefix=prefix):
                self.assertIn("<ul>", self.markdown_to(prefix + "\n- tea\n- milk\n"))
        page = self.markdown_to("Price `$$`\n\n$$\nx =\n- y\n$$\n\nBuy\n- tea\n- milk\n")
        self.assertIn("\nx =\n- y\n", page)
        self.assertEqual(page.count("<ul>"), 1)

    def test_a_number_inside_a_paragraph_is_not_a_list(self):
        text = "Written in\n1986. A good year for\nJ. Smith and\n(c) 2020 Others.\n"
        page = self.markdown_to(text)
        self.assertNotIn("<li>", page)
        self.assertEqual(" ".join(re.sub("<[^>]*>", "", page).split()), " ".join(text.split()))
        for text, items in (("5. five\n6. six\n", 2), ("a) one\nmore\nb) two\n", 2), ("Text\n\n3. three\n", 1)):
            self.assertEqual(self.markdown_to(text).count("<li>"), items, text)
        code = "```\ntext\n2. two\n# three\n```\n"
        self.assertIn("text\n2. two\n# three", self.markdown_to(code))

    def test_only_real_lists_and_headings_get_an_empty_line(self):
        for text, expected in (("---\n# note\ntitle: X\n---\nBody\n", "<p>Body</p>"),
                               ("$$\nx =\n- y\n$$\n", "\nx =\n- y\n"),
                               ("No | b\n--- | ---\n# | 3\n", "<td>#</td>"),
                               ("<pre>\na\n# b\n- c\n</pre>\n", "a\n# b\n- c"),
                               ("Title\n=====\nText\n", '<h1 id="title">Title</h1>'),
                               ("> Say\n> - a\n> - b\n", "<li>a</li>")):
            self.assertIn(expected, self.markdown_to(text), text)
        self.assertNotIn("<h1", self.markdown_to("---\n# note\ntitle: X\n---\nBody\n"))

    def test_columns_of_right_to_left_tables_start_at_the_right(self):
        table = "| {} | b |\n|---|---|\n| 1 | 2 |\n"
        document = self.markdown_to(table.format("\u0646\u0627\u0645") + "\nText\n\n" + table.format("name"), "docx")
        first, second = document.split("<w:tbl>")[1:]
        self.assertIn("<w:bidiVisual", first)
        self.assertNotIn("<w:bidiVisual", second)
        ElementTree.fromstring(document)

    def test_a_direction_set_by_the_author_stays(self):
        self.assertIn('dir="ltr"', self.markdown_to("# \u06cc\u06c1 {dir=ltr}\n"))
        centred = '<p align="center">\u06cc\u06c1 \u0645\u062a\u0646</p>'
        self.assertNotIn("<div", self.markdown_to(centred + "\n"))

    def test_right_to_left_text_is_laid_out_that_way(self):
        text = ("# \u0631\u067e\u0648\u0631\u0679\n\n\u06cc\u06c1 **\u0627\u06c1\u0645** version 2.0\n\n- \u0627\u06cc\u06a9\n\n  ```\n  run()\n  ```\n\n"
                "English \u0633\u0644\u0627\u0645 text\n\n```\ncode\n```\n\nWeb \u0634\u0627\u0645\u0644 \u06a9\u0631\u06cc\u06ba\n")
        page = self.markdown_to(text)
        self.assertRegex(page, r'<h1 [^>]*dir="rtl"')
        self.assertRegex(page, r'(?s)<div dir="rtl">\s*<p>.*?</p>\s*<ul>.*<div dir="ltr">\s*<pre>.*</ul>\s*</div>\s*<p>English')
        self.assertRegex(page, r'(?s)<pre><code>code</code></pre>\s*<div dir="rtl">\s*<p>Web')
        document = self.markdown_to(text, "docx")
        for paragraph in re.findall(r"(?s)<w:p>.*?</w:p>", document):
            words = "".join(re.findall(r"<w:t[^>]*>([^<]*)", paragraph))
            self.assertEqual("<w:bidi" in paragraph, words not in ("run()", "code") and not words.startswith("English"), words)
        self.assertIn('writing-mode="rl-tb"', self.markdown_to(text, "odt"))

    def test_left_to_right_text_gets_no_direction(self):
        text = "# Caf\u00e9\n\nOne \u4f60\u597d \u043f\u0440\u0438\u0432\u0435\u0442 \u0939\u093f\n\n123\n\n- a\n"
        self.assertNotIn("dir=", self.markdown_to(text))
        self.assertNotIn("<w:bidi", self.markdown_to(text, "docx"))

    def page(self, head, text, encoding):
        """The HTML that a page saved in an older encoding becomes."""
        path = os.path.join(self.tmp, "page.html")
        with open(path, "wb") as f:
            f.write(f"{head}<p>{text}</p>".encode(encoding))
        return self.text(path, "html")

    def test_web_pages_are_read_in_the_encoding_they_name(self):
        for name, encoding, text in (
            ("windows-1251", "cp1251", "\u041f\u0440\u0438\u0432\u0435\u0442"),
            ("KOI8-R", "koi8-r", "\u041f\u0440\u0438\u0432\u0435\u0442"),
            ("iso-8859-2", "iso-8859-2", "\u0141\u00f3d\u017a"),
            ("windows-1256", "cp1256", "\u0645\u0631\u062d\u0628\u0627"),
            ("iso-8859-8-i", "iso-8859-8", "\u05e9\u05dc\u05d5\u05dd"),
            ("windows-874", "cp874", "\u0e2a\u0e27\u0e31\u0e2a\u0e14\u0e35"),
            ("Shift_JIS", "cp932", "\u65e5\u672c\u8a9e \u2460"),
            ("x-sjis", "cp932", "\u65e5\u672c\u8a9e"),
            ("Big5", "cp950", "\u5b8f\u7881"),
            ("ISO-2022-JP", "iso2022_jp", "\u65e5\u672c\u8a9e"),
            ("tis-620", "cp874", "\u201c\u0e44\u0e17\u0e22\u201d"),
            ("gb2312", "gbk", "\u4e2d\u6587 \u9555"),
            ("euc-kr", "cp949", "\ud55c\uad6d\uc5b4 \ub620"),
            ("iso-8859-1", "cp1252", "\u201ccaf\u00e9\u201d \u20ac5"),
        ):
            with self.subTest(name=name):
                self.assertIn(f"<p>{text}</p>", self.page(f'<meta charset="{name}">', text, encoding))
        for head in ("<META content='text/html; charset=windows-1251' http-equiv=Content-Type>",
                     '<?xml version="1.0" encoding="windows-1251"?>\n'):
            with self.subTest(head=head):
                self.assertIn("<p>\u041f\u0440\u0438\u0432\u0435\u0442</p>", self.page(head, "\u041f\u0440\u0438\u0432\u0435\u0442", "cp1251"))

    def test_a_wrong_or_missing_encoding_name_changes_nothing(self):
        text = "\u201ccaf\u00e9\u201d \u20ac5"
        for name in ("no-such-name", "utf-8", "utf-16", "utf-7", "idna", "hex", ""):
            with self.subTest(name=name):
                self.assertIn(f"<p>{text}</p>", self.page(f'<meta charset="{name}">', text, "cp1252"))
        for encoding in ("utf-8", "utf-8-sig", "utf-16"):
            with self.subTest(encoding=encoding):
                self.assertIn(f"<p>{text}</p>", self.page('<meta charset="windows-1251">', text, encoding))
        note = os.path.join(self.tmp, "note.md")
        with open(note, "wb") as f:
            f.write(f'`<meta charset="windows-1251">` \n\n{text}'.encode("cp1252"))
        self.assertIn(text, self.text(note, "html"))

    def test_accents_and_quotes_survive_older_text_files(self):
        text = "\u201ccaf\u00e9\u201d \u2013 \u20ac5"
        for encoding in ("utf-8", "utf-8-sig", "utf-16", "cp1252"):
            for name, body in (("note.md", text), ("page.html", f"<p>{text}</p>"), ("NOTE.TXT", text)):
                with self.subTest(encoding=encoding, name=name):
                    path = os.path.join(self.tmp, name)
                    with open(path, "w", encoding=encoding) as f:
                        f.write(body)
                    self.assertIn(text, self.text(path, "html"))

    def table(self, text, encoding="utf-8", fmt="html"):
        """The rows of the table that a CSV becomes."""
        path = os.path.join(self.tmp, "table.csv")
        with open(path, "w", encoding=encoding, newline="") as f:
            f.write(text)
        page = self.text(path, "html") if fmt == "html" else ""
        if fmt == "docx":
            with zipfile.ZipFile(self.convert(path, fmt)["result"]["outputs"]["document"]["path"]) as package:
                page = package.read("word/document.xml").decode()
        cells = r"<w:tc>(.*?)</w:tc>" if fmt == "docx" else r"<t[hd][^>]*>(.*?)</t[hd]>"
        rows = re.findall(r"<w:tr>.*?</w:tr>" if fmt == "docx" else r"<tr>.*?</tr>", page, re.DOTALL)
        return [[re.sub(r"<[^>]+>", "", cell) for cell in re.findall(cells, row, re.DOTALL)] for row in rows]

    def test_csv_columns_whatever_separates_them(self):
        rows = [["Name", "Price", "City"], ["Anna", "1,50", "K\u00f6ln"], ["Ben", "2,75", "Bonn"]]
        for separator, encoding in ((";", "utf-8"), (";", "utf-8-sig"), (";", "cp1252"), ("\t", "utf-8"), ("\t", "utf-16")):
            for end in ("\n", "\r\n", "\r"):
                with self.subTest(separator=separator, encoding=encoding, end=end):
                    self.assertEqual(self.table("".join(separator.join(row) + end for row in rows), encoding), rows)
        self.assertEqual(self.table("Name;Price;City\nAnna;1,50;K\u00f6ln\nBen;2,75;Bonn\n", fmt="docx"), rows)
        self.assertEqual(self.table("sep=|\nName|Price\nAnna|1,50\n"), [["Name", "Price"], ["Anna", "1,50"]])

    def test_quoted_separators_do_not_choose_the_wrong_columns(self):
        for separator, inside in ((",", ";"), ("\t", ";"), (";", ",")):
            with self.subTest(separator=separator, inside=inside):
                text = f'Name{separator}"Size{inside} cm"\nAnna{separator}"1{inside} 2"\n'
                self.assertEqual(self.table(text), [["Name", f"Size{inside} cm"], ["Anna", f"1{inside} 2"]])
        self.assertEqual(self.table('Name,"Size\tcm"\nAnna,"1\t2"\n'), [["Name", "Size cm"], ["Anna", "1 2"]])

    def test_csv_ambiguous_columns_and_uneven_rows(self):
        for text, rows in (
            ("id,authors; editors,title\n1,Smith; Jones,Book\n", [["id", "authors; editors", "title"], ["1", "Smith; Jones", "Book"]]),
            ('Name,"Size; cm"\nAnna,"1; 2",extra\n', [["Name", "Size; cm", ""], ["Anna", "1; 2", "extra"]]),
            ('Name;"Size, cm"\nAnna;"1, 2"\nTotal\n', [["Name", "Size, cm"], ["Anna", "1, 2"], ["Total", ""]]),
        ):
            with self.subTest(text=text):
                self.assertEqual(self.table(text), rows)

    def test_csv_separators_inside_the_text_stay(self):
        for text, rows in (
            ("Name,Note\nAnna,tea; milk\nBen,none\n", [["Name", "Note"], ["Anna", "tea; milk"], ["Ben", "none"]]),
            ("Note\ntea; milk\n", [["Note"], ["tea; milk"]]),
            ("Tea; milk\nyes\n", [["Tea; milk"], ["yes"]]),
            ("tea; milk,Price\nyes; no,1\nno\n", [["tea; milk", "Price"], ["yes; no", "1"], ["no", ""]]),
            ('Name;Note\nAnna;"a;b ""c"""\n', [["Name", "Note"], ["Anna", 'a;b "c"']]),
            ('Name, Note\nAnna, "a, b"\n', [["Name", "Note"], ["Anna", "a, b"]]),
        ):
            with self.subTest(text=text):
                self.assertEqual(self.table(text), rows)

    def test_csv_rows_of_other_lengths_lose_nothing(self):
        self.assertEqual(self.table("Name;Price\nAnna;1,50;late\nTotal\n"),
                         [["Name", "Price", ""], ["Anna", "1,50", "late"], ["Total", "", ""]])
        self.assertEqual(self.table("a,b\n\n1,2,3\n"), [["a", "b", ""], ["1", "2", "3"]])


W = ('xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
     'xmlns:w14="http://schemas.microsoft.com/office/word/2010/wordml" '
     'xmlns:w15="http://schemas.microsoft.com/office/word/2012/wordml" '
     'xmlns:mc="http://schemas.openxmlformats.org/markup-compatibility/2006" '
     'xmlns:wps="http://schemas.microsoft.com/office/word/2010/wordprocessingShape"')
CLIENT = 'w:id="1" w:author="Client" w:date="2026-12-01T10:00:00Z"'
LAWYER = 'w:id="2" w:author="Lawyer" w:date="2026-12-02T11:30:00Z"'


def run(text, tag="t", look=""):
    return f'<w:r>{look}<w:{tag} xml:space="preserve">{text}</w:{tag}></w:r>'


def paragraph(*parts, style=""):
    return "<w:p>" + (f'<w:pPr><w:pStyle w:val="{style}"/></w:pPr>' if style else "") + "".join(parts) + "</w:p>"


def added(text, who=CLIENT, tag="ins"):
    return f"<w:{tag} {who}>{run(text)}</w:{tag}>"


def removed(text, who=CLIENT):
    return f"<w:del {who}>{run(text, 'delText')}</w:del>"


def commented(number, *parts):
    return (f'<w:commentRangeStart w:id="{number}"/>' + "".join(parts) +
            f'<w:commentRangeEnd w:id="{number}"/><w:r><w:commentReference w:id="{number}"/></w:r>')


def comment(number, text, who="Client"):
    return (f'<w:comment w:id="{number}" w:author="{who}" w:date="2026-12-01T10:00:00Z">'
            f'<w:p w14:paraId="0000000{number}">{run(text)}</w:p></w:comment>')


def text_box(*boxes):
    """One drawing. With several boxes it is a group of shapes."""
    inside = "".join(f"<w:txbxContent>{box}</w:txbxContent>" for box in boxes)
    return ('<w:r><mc:AlternateContent><mc:Choice Requires="wps"><w:drawing><wps:txbx>' + inside + "</wps:txbx></w:drawing></mc:Choice>"
            "<mc:Fallback><w:pict>" + inside + "</w:pict></mc:Fallback></mc:AlternateContent></w:r>")


class TrackedChangesTests(AdapterCase):
    """Word files are written here part by part, so that each test shows exactly what Word would have saved."""

    def word(self, *body, name="contract.docx", **parts):
        types = "http://schemas.openxmlformats.org/package/2006/content-types"
        package = "http://schemas.openxmlformats.org/package/2006/relationships"
        office = "http://schemas.openxmlformats.org/officeDocument/2006/relationships/"
        roots = {"comments": "comments", "commentsExtended": "w15:commentsEx", "footnotes": "footnotes", "header1": "hdr", "footer2": "ftr",
                 "styles": "styles"}
        path = os.path.join(self.tmp, name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("[Content_Types].xml", f'<Types xmlns="{types}"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.'
                       'relationships+xml"/><Default Extension="xml" ContentType="application/xml"/></Types>')
            z.writestr("_rels/.rels", f'<Relationships xmlns="{package}"><Relationship Id="r1" Type="{office}officeDocument" '
                       'Target="word/document.xml"/></Relationships>')
            z.writestr("word/document.xml", f"<w:document {W}><w:body>{''.join(body)}</w:body></w:document>")
            links = "".join(f'<Relationship Id="r{i}" Type="{office}{part.rstrip("0123456789")}" Target="{part}.xml"/>'
                            for i, part in enumerate(parts, 2))
            z.writestr("word/_rels/document.xml.rels", f'<Relationships xmlns="{package}">{links}</Relationships>')
            for part, inside in parts.items():
                tag = roots[part] if ":" in roots[part] else "w:" + roots[part]
                z.writestr(f"word/{part}.xml", f"<{tag} {W}>{inside}</{tag}>")
        return path

    def reply(self, path, **settings):
        return self.call({"method": "invoke", "params": {
            "capability": "document.extract.tracked-changes@1", "settings": {"show": "all", **settings},
            "inputs": {"document": {"path": path, "format": "docx"}}, "output_dir": self.tmp}})[0]

    def changes(self, path, **settings):
        reply = self.reply(path, **settings)
        self.assertNotIn("error", reply)
        outputs = reply["result"]["outputs"]
        with open(outputs["changes"]["path"], encoding="utf-8") as f:
            data = json.load(f)
        with open(outputs["report"]["path"], encoding="utf-8") as f:
            self.report = f.read()
        self.warnings = " ".join(outputs["changes"]["props"].get("warnings", []))
        return data

    def listed(self, path, *keys, **settings):
        return [tuple(e.get(key) for key in keys) for e in self.changes(path, **settings)["changes"]]

    def test_lists_who_changed_what_and_where(self):
        path = self.word(paragraph(run("Payment"), style="Heading1"),
                         paragraph(run("The fee is "), removed("5,000"), added("3,000", LAWYER), run(" dollars.")),
                         paragraph(removed("The client may cancel at any time.")),
                         styles='<w:style w:type="paragraph" w:styleId="Heading1"><w:name w:val="heading 1"/></w:style>')
        data = self.changes(path)
        self.assertEqual(data["changes"][0], {
            "number": 1, "kind": "deletion", "author": "Client", "date": "2026-12-01T10:00:00Z", "text": "5,000",
            "before": "The fee is ", "after": "3,000 dollars.", "where": "body", "heading": "Payment"})
        self.assertEqual([(e["kind"], e["author"], e["text"]) for e in data["changes"][1:]], [
            ("insertion", "Lawyer", "3,000"), ("deletion", "Client", "The client may cancel at any time.")])
        self.assertEqual(data["authors"], ["Client", "Lawyer"])
        self.assertEqual((data["counts"]["insertions"], data["counts"]["deletions"], data["counts"]["unread_letters"]), (1, 2, 0))
        self.assertEqual(self.warnings, "")
        self.assertIn("The fee is <del>5,000</del><ins>3,000</ins> dollars.", self.report)
        self.assertIn("Found: 1 insertion, 2 deletions.", self.report)
        self.changes(path, show="comments")
        self.assertNotIn("The fee", self.report)

    def test_comments_quote_their_text_and_name_the_comment_they_answer(self):
        extended = ('<w15:commentEx w15:paraId="00000003" w15:done="1"/>'
                    '<w15:commentEx w15:paraId="00000004" w15:paraIdParent="00000003" w15:done="1"/>')
        path = self.word(paragraph(run("Due in "), commented(3, commented(4, run("30 days"))), run(".")),
                         paragraph(commented(5, removed("No refunds."))),
                         comments=comment(3, "Make it 60?") + comment(4, "Agreed.", "Lawyer") + comment(5, "Why?") + comment(6, "Attached to nothing"),
                         commentsExtended=extended)
        self.assertEqual(self.listed(path, "number", "author", "text", "on", "reply_to", "resolved", show="comments"), [
            (1, "Client", "Make it 60?", "30 days", None, True), (2, "Lawyer", "Agreed.", "30 days", 1, True),
            (3, "Client", "Why?", "No refunds.", None, False), (5, "Client", "Attached to nothing", "", None, False)])
        self.assertIn("Reply to 1 (resolved)", self.report)
        self.assertIn("Due in <sup>[1]</sup><sup>[2]</sup>30 days.", self.report)
        self.assertRegex(self.report, r"(?s)attached to no text.*Attached to nothing")

    def test_a_comment_can_span_paragraphs(self):
        start, end = commented(3, "\0").split("\0")
        path = self.word(paragraph(run("Before. "), start, run("One")), paragraph(run("two"), end, run(" after")), comments=comment(3, "Hm"))
        self.assertEqual(self.listed(path, "on"), [("One\ntwo",)])

    def test_moved_text_is_not_shown_as_deleted(self):
        path = self.word(paragraph(added("Clause 4", tag="moveFrom")), paragraph(run("x")), paragraph(added("Clause 4", tag="moveTo")))
        self.assertEqual(self.listed(path, "kind", "author", "text"), [("moved-from", "Client", "Clause 4"), ("moved-to", "Client", "Clause 4")])
        self.assertEqual(self.changes(path)["counts"]["moves"], 1)

    def test_reads_tables_notes_and_page_margins(self):
        note = '<w:footnote w:id="7">' + paragraph(removed("old note")) + "</w:footnote>"
        path = self.word("<w:tbl><w:tr><w:tc>" + paragraph(added("cell")) + "</w:tc></w:tr></w:tbl>",
                         paragraph(run("See"), '<w:r><w:footnoteReference w:id="7"/></w:r>'),
                         footnotes=note, header1=paragraph(run("Draft "), added("two")), footer2=paragraph(removed("Secret")))
        self.assertEqual(sorted(self.listed(path, "where", "kind", "text")), [
            ("body", "insertion", "cell"), ("footer", "deletion", "Secret"), ("header", "insertion", "two"), ("note", "deletion", "old note")])

    def test_a_text_box_does_not_hide_the_paragraph_it_is_attached_to(self):
        path = self.word(paragraph(run("Start "), added("one"), text_box(paragraph(run("Box "), added("two"))), removed("three"), run(" end")),
                         paragraph(added("four")))
        self.assertEqual(self.listed(path, "text", "before", "after"), [
            ("one", "Start ", " end"), ("three", "Start one", " end"), ("two", "Box ", ""), ("four", "", "")])
        self.assertEqual(self.warnings, "")

    def test_reads_every_box_of_a_group_and_a_box_inside_a_box(self):
        inner = paragraph(run("c "), text_box(paragraph(added("three"))))
        path = self.word(paragraph(run("a "), text_box(paragraph(added("one")), paragraph(added("two"))), text_box(inner), run("z")))
        self.assertEqual(self.listed(path, "text"), [("one",), ("two",), ("three",)])
        self.assertEqual(self.warnings, "")

    def test_reads_titles_and_other_paragraphs_with_a_special_style(self):
        names = ("Title", "Subtitle", "Author", "Date", "Abstract", "Source Code", "Definition Term", "Definition")
        styles = "".join(f'<w:style w:type="paragraph" w:styleId="S{i}"><w:name w:val="{name}"/></w:style>' for i, name in enumerate(names))
        path = self.word(*(paragraph(run("Old "), added(name), style=f"S{i}") for i, name in enumerate(names)), paragraph(run("Text")), styles=styles)
        self.assertEqual(self.listed(path, "text"), [(name,) for name in names])
        self.assertEqual(self.warnings, "")

    def test_joins_the_pieces_of_one_edit_and_keeps_nested_edits_apart(self):
        inside = f"<w:ins {CLIENT}>{run('kept ')}<w:del {LAWYER}>{run('struck', 'delText')}</w:del></w:ins>"
        path = self.word(paragraph(added("one "), added("two "), added("three", LAWYER)), paragraph(inside))
        self.assertEqual(self.listed(path, "kind", "author", "text"), [
            ("insertion", "Client", "one two "), ("insertion", "Lawyer", "three"),
            ("insertion", "Client", "kept "), ("deletion", "Lawyer", "struck")])
        self.assertEqual(self.warnings, "")

    def test_keeps_adjacent_edits_by_one_author_on_different_dates(self):
        later = CLIENT.replace('id="1"', 'id="2"').replace("12-01", "12-18")
        path = self.word(paragraph(added("Total "), added("amount", later)))
        self.assertEqual(self.listed(path, "text", "date"), [
            ("Total ", "2026-12-01T10:00:00Z"), ("amount", "2026-12-18T10:00:00Z")])

    def test_shows_a_space_added_or_removed_between_words(self):
        path = self.word(paragraph(run("New"), added(" "), run("York")),
                         paragraph(run("New"), removed(" "), run("York")))
        self.assertEqual(self.listed(path, "kind", "text", "before", "after"), [
            ("insertion", " ", "New", "York"), ("deletion", " ", "New", "York")])

    def test_says_what_it_does_not_list(self):
        look = f"<w:rPr><w:b/><w:rPrChange {CLIENT}><w:rPr/></w:rPrChange></w:rPr>"
        split = f"<w:p><w:pPr><w:rPr><w:ins {CLIENT}/></w:rPr></w:pPr>{run('same')}</w:p>"
        unknown = "<w:future>" + added("unseen") + "</w:future>"
        data = self.changes(self.word(paragraph(run("bold", look=look)), split, paragraph(run("a"), unknown)))
        self.assertEqual({k: data["counts"][k] for k in ("formatting", "paragraph_breaks")}, {"formatting": 1, "paragraph_breaks": 1})
        self.assertIn("look of the text", self.warnings)
        self.assertIn("a paragraph was only split", self.warnings)
        self.assertIn("counted but not listed", self.report)
        self.assertEqual((data["changes"], data["counts"]["unread_letters"]), ([], 6))
        self.assertIn("6 letters of changed text could not be read", self.warnings)

    def test_explains_which_split_paragraphs_are_counted(self):
        mark = f"<w:pPr><w:rPr><w:ins {CLIENT}/></w:rPr></w:pPr>"
        for edit, breaks, kinds in (("", 1, []), (added("new"), 0, ["insertion"]), (removed("old"), 0, ["deletion"])):
            with self.subTest(edit=edit):
                data = self.changes(self.word(f"<w:p>{mark}{run('same ')}{edit}</w:p>", paragraph(run("end"))))
                self.assertEqual((data["counts"]["paragraph_breaks"], [c["kind"] for c in data["changes"]]), (breaks, kinds))
                self.assertIn("also has changed text is not counted", data["about"]["paragraph_breaks"])

    def structure(self, *body, **parts):
        """What is counted and not listed, without the zeros."""
        names = ("formatting", "paragraph_breaks", "table_rows", "table_cells", "objects")
        counts = self.changes(self.word(*body, paragraph(run("end")), **parts))["counts"]
        return {name: counts[name] for name in names if counts[name]}

    def test_counts_empty_paragraphs_that_were_added_or_removed(self):
        for tag in ("ins", "del", "moveFrom", "moveTo"):
            empty = f"<w:p><w:pPr><w:rPr><w:{tag} {CLIENT}/></w:rPr></w:pPr></w:p>"
            with self.subTest(tag=tag):
                self.assertEqual(self.structure(empty), {"paragraph_breaks": 1})
                self.assertIn("1 place where a paragraph was only split, joined or left empty", self.warnings)
        self.assertEqual(self.structure(empty, empty), {"paragraph_breaks": 2})
        self.assertEqual(self.structure(footnotes=f'<w:footnote w:id="7">{empty}</w:footnote>', header1=empty), {"paragraph_breaks": 2})
        self.assertEqual(self.structure(paragraph(text_box(empty))), {"paragraph_breaks": 1})

    def test_counts_table_rows_and_cells_that_were_added_or_removed(self):
        def table(text, row="", cell=""):
            return f"<w:tbl><w:tr><w:trPr>{row}</w:trPr><w:tc><w:tcPr>{cell}</w:tcPr>{text}</w:tc></w:tr></w:tbl>"

        same = paragraph(run("same"))
        for tag in ("ins", "del"):
            with self.subTest(tag=tag):
                self.assertEqual(self.structure(table(same, row=f"<w:{tag} {CLIENT}/>")), {"table_rows": 1})
                self.assertIn("1 table row was added or removed", self.warnings)
                self.assertIn("1 table row was added or removed", self.report)
        for tag in ("cellIns", "cellDel", "cellMerge"):
            with self.subTest(tag=tag):
                self.assertEqual(self.structure(table(same, cell=f"<w:{tag} {CLIENT}/>")), {"table_cells": 1})
                self.assertIn("1 table cell was added, removed or merged", self.warnings)
        # an empty cell of a new row is part of the row, and its text is still listed
        empty = f"<w:p><w:pPr><w:rPr><w:ins {CLIENT}/></w:rPr></w:pPr></w:p>"
        new = table(empty + paragraph(added("new")), row=f"<w:ins {CLIENT}/>")
        self.assertEqual(self.structure(new), {"table_rows": 1})
        self.assertEqual(self.listed(self.word(new), "kind", "text"), [("insertion", "new")])

    def test_counts_edits_that_have_no_text(self):
        def edit(inside, tag="ins"):
            return f"<w:{tag} {CLIENT}>{inside}</w:{tag}>"

        for inside in ("<w:r><w:object/></w:r>", "<w:r><w:drawing/></w:r>", "<w:r><w:instrText> PAGE </w:instrText></w:r>"):
            with self.subTest(inside=inside):
                self.assertEqual(self.structure(paragraph(run("a"), edit(inside))), {"objects": 1})
                self.assertIn("1 object, drawing or field was added or removed", self.warnings)
        # a picture that can be read is listed, here one that Pandoc wrote itself
        note = os.path.join(self.tmp, "picture.md")
        with open(note, "w", encoding="utf-8") as f:
            f.write("Before ![](data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==) after\n")
        made = self.call({"method": "invoke", "params": {"capability": "document.convert.markup@1", "settings": {"format": "docx"},
                                                         "inputs": {"document": {"path": note}}, "output_dir": self.tmp}})[0]
        made = made["result"]["outputs"]["document"]["path"]
        path = os.path.join(self.tmp, "picture.docx")
        with zipfile.ZipFile(made) as source, zipfile.ZipFile(path, "w") as package:
            for info in source.infolist():
                data = source.read(info).decode("latin-1")
                if info.filename == "word/document.xml":
                    data, found = re.subn(r"(<w:r>(?:(?!</w:r>).)*<w:drawing>.*?</w:r>)", lambda m: edit(m[1]), data, flags=re.DOTALL)
                    self.assertEqual(found, 1)
                package.writestr(info, data.encode("latin-1"))
        data = self.changes(path)
        self.assertEqual(([(e["kind"], e["text"]) for e in data["changes"]], data["counts"]["objects"]), ([("insertion", "[picture]")], 0))
        numbered = f'<w:p><w:pPr><w:numPr><w:numId w:val="1"/><w:ins {CLIENT}/></w:numPr></w:pPr>{run("item")}</w:p>'
        self.assertEqual(self.structure(numbered), {"formatting": 1})
        # the text that a field shows is listed, and an edit with nothing in it is no change
        field = edit("<w:r><w:instrText> PAGE </w:instrText></w:r><w:r><w:t>7</w:t></w:r>")
        self.assertEqual((self.structure(paragraph(field)), self.warnings), ({}, ""))
        self.assertEqual((self.structure(paragraph(edit(""), edit("<w:r/>"))), self.warnings), ({}, ""))

    def test_show_picks_changes_or_comments(self):
        path = self.word(paragraph(commented(3, added("new"))), comments=comment(3, "Why?"))
        self.assertEqual(self.listed(path, "kind"), [("comment",), ("insertion",)])
        self.assertEqual(self.listed(path, "kind", show="changes"), [("insertion",)])
        self.assertEqual(self.listed(path, "kind", show="comments"), [("comment",)])

    def test_the_report_keeps_text_as_text_and_urdu_from_the_right(self):
        urdu = "\u0646\u06cc\u0627 \u0645\u0639\u0627\u06c1\u062f\u06c1"
        path = self.word(paragraph(added("&lt;script&gt;alert(1)&lt;/script&gt;")), paragraph(added(urdu)))
        self.assertEqual(self.listed(path, "text"), [("<script>alert(1)</script>",), (urdu,)])
        self.assertNotIn("<script", self.report)
        self.assertIn(f'<p dir="auto"><ins>{urdu}</ins></p>', self.report)

    def test_a_document_without_changes_gives_an_empty_list(self):
        data = self.changes(self.word(paragraph(run("Final text"))))
        self.assertEqual((data["changes"], data["authors"], set(data["counts"].values())), ([], [], {0}))
        self.assertIn("Found: none.", self.report)

    def test_reads_a_file_whose_folder_has_letters_outside_english(self):
        path = self.word(paragraph(added("new")), name="\u0645\u062d\u0645\u062f \u0639\u0644\u06cc/Jos\u00e9.docx")
        self.assertEqual(self.listed(path, "text"), [("new",)])

    def test_explains_files_it_cannot_read(self):
        def file(name, data):
            path = os.path.join(self.tmp, name)
            with open(path, "wb") as f:
                f.write(data)
            return path
        whole = self.word(paragraph(run("x")))
        cut = self.word(f"<w:p>{run('x')}", name="cut.docx")
        entity = self.word(paragraph(added("x")), name="entity.docx")
        with zipfile.ZipFile(entity) as z:
            parts = {name: z.read(name) for name in z.namelist()}
        parts["word/document.xml"] = b'<!DOCTYPE d [<!ENTITY a "aaaa">]>' + parts["word/document.xml"]
        with zipfile.ZipFile(entity, "w") as z:
            for name, data in parts.items():
                z.writestr(name, data)
        with open(whole, "rb") as f:
            half = f.read()[:300]
        for path, words in ((file("locked.docx", b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1" + bytes(600)), "password"),
                            (SAMPLE_MD, "only Word files"), (file("half.docx", half), "only Word files"),
                            (cut, "damaged"), (entity, "document type")):
            with self.subTest(words=words):
                error = self.reply(path)["error"]["data"]
                self.assertIn(words, error["message"])
                self.assertNotIn("supported markup", error["fix"])


if __name__ == "__main__":
    unittest.main()
