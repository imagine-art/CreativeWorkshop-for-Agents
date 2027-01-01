"""Provider tests for slides, run inside the tool's own environment.

    .cw/envs/python-pptx/bin/python -I providers/python-pptx/tests/test_adapter.py
"""
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
import zipfile

from PIL import Image
from pptx import Presentation
from pptx.oxml.ns import qn
from pptx.util import Inches

HERE = os.path.dirname(os.path.abspath(__file__))
ADAPTER = os.path.join(os.path.dirname(HERE), "src", "adapter.py")
sys.path.insert(0, os.path.dirname(ADAPTER))
import build  # noqa: E402
import look  # noqa: E402
import measure  # noqa: E402
from source import read  # noqa: E402
from stop import Stop  # noqa: E402

LONG = "One point that is long enough to need a second line on this slide, because it says a lot of things"


class Files(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name

    def file(self, content, name="in.md"):
        path = os.path.join(self.folder, name)
        with open(path, "wb") as f:
            f.write(content if isinstance(content, bytes) else content.encode())
        return path

    def zip(self, **pictures):
        path = os.path.join(self.folder, "pictures.zip")
        with zipfile.ZipFile(path, "w") as archive:
            for name, content in pictures.items():
                archive.writestr(name.replace("_", "."), content)
        return path

    @staticmethod
    def picture(size=(400, 300), kind="PNG", **how):
        out = io.BytesIO()
        Image.new("RGB", size, "#336699").save(out, kind, **how)
        return out.getvalue()

    def make(self, text, pictures=None, template=None, **settings):
        made = build.write(self.file(text), pictures, template, settings, self.folder)["document"]
        return Presentation(made["path"]), made["props"]

    def stops(self, code, call, *args, **settings):
        with self.assertRaises(Stop) as caught:
            call(*args, **settings)
        self.assertEqual(caught.exception.code, code)
        self.assertTrue(caught.exception.fix)
        return f"{caught.exception} {caught.exception.fix}"

    @staticmethod
    def words(slide):
        return [shape.text_frame.text for shape in slide.shapes if shape.has_text_frame and shape.text_frame.text]


class Reading(Files):
    def slides(self, text):
        return read(self.file(text))[1]

    def test_what_starts_a_slide(self):
        for text, titles in {"## A\n\nx\n\n## B\n\ny": ["A", "B"], "x\n\n---\n\ny": ["", ""], "## A\n\nx\n\n---\n\n## B": ["A", "B"], "words\n---\nmore": ["", ""],
                             "# A\n\n### small\n\ny": ["A"], "\n---\n\n---\n## A": ["A"], "```\n# no slide\n---\n```\n": [""]}.items():
            with self.subTest(text):
                self.assertEqual(["".join(run.text for run in slide.title or []) for slide in self.slides(text)], titles)

    def test_front_lines(self):
        about, slides = read(self.file("---\ntitle: \"My: deck\"\nauthor: Ann\n---\n\n## A\n\nx"))
        self.assertEqual((about["title"], len(slides), slides[0].level), ("My: deck", 2, 1))

    def test_notes_and_columns(self):
        slide = self.slides("## A\n\nleft\n|||\nright\nNote: say hello\n\nand bye\n\n<!-- quietly -->")[0]
        self.assertEqual(slide.notes, ["say hello", "and bye", "quietly"])
        self.assertEqual([[para.runs[0].text for block in column for para in block.paras] for column in slide.columns], [["left"], ["right"]])
        slide = self.slides("```\nNote: code\n|||\n```")[0]
        self.assertEqual((slide.notes, slide.columns[0][0].lines), ([], ["Note: code", "|||"]))

    def test_lists(self):
        paras = self.slides("3. a\n\n   more\n4. b\n   - c\n     - d\n5. e")[0].columns[0][0].paras
        self.assertEqual([(para.kind, para.level, para.first, para.runs[0].text) for para in paras],
                         [("number", 0, 3, "a"), ("text", 1, None, "more"), ("number", 0, 4, "b"), ("bullet", 1, None, "c"), ("bullet", 2, None, "d"), ("number", 0, 5, "e")])

    def test_mistakes(self):
        for code, text in {"source.empty": "", "chart.kind": "```chart cake\na,b\nx,1\n```", "chart.empty": "```chart bar\na,b\n```", "chart.not-a-number": "```chart bar\na,b\nx,1.2.3\n```",
                           "chart.uneven": "```chart bar\na,b\nx,1,200\n```", "chart.pie": "```chart pie\na,b\nx,-1\n```", "slides.columns": "a\n|||\nb\n|||\nc\n|||\nd"}.items():
            with self.subTest(code):
                self.stops(code, read, self.file(text))
        self.stops("source.not-markdown", read, self.file(b"%PDF-1.7"))
        self.stops("source.encoding", read, self.file("Größe".encode("latin-1")))


class Making(Files):
    def test_words_stay_words_in_the_right_places(self):
        deck, props = self.make("# Title\n\nUnder it\n\n## Points\n\n- **One** [link](https://example.com)\n  - Two\n\nNote: hush\n\n# Part")
        self.assertEqual(props["slides"], 3)
        self.assertEqual([slide.slide_layout.name for slide in deck.slides], ["Title Slide", "Title and Content", "Section Header"])
        self.assertEqual([slide.shapes.title.text for slide in deck.slides], ["Title", "Points", "Part"])
        body = next(shape for shape in deck.slides[1].placeholders if shape.placeholder_format.idx == 1)
        self.assertEqual([(para.text, para.level) for para in body.text_frame.paragraphs], [("One link", 0), ("Two", 1)])
        runs = body.text_frame.paragraphs[0].runs
        self.assertTrue(runs[0].font.bold)
        self.assertEqual(runs[-1].hyperlink.address, "https://example.com")
        self.assertEqual(deck.slides[1].notes_slide.notes_text_frame.text, "hush")
        self.assertEqual(deck.core_properties.title, "Title")

    def test_charts_hold_their_numbers(self):
        cases = {"column": "a,b,c\nx,\"1,200\",-2.5\ny,,3", "bar": "a,b\nx,1", "line": "a,b\nx,1\ny,2", "area": "a,b\nx,1\ny,2", "pie": "a,b\nx,30%\ny,70%", "donut": "a,b\nx,1\ny,2"}
        for kind, table in cases.items():
            with self.subTest(kind):
                deck, _ = self.make(f"## A\n\n```chart {kind} My title\n{table}\n```")
                chart = next(shape.chart for shape in deck.slides[0].shapes if shape.has_chart)
                self.assertEqual(chart.chart_title.text_frame.text, "My title")
                values = [list(series.values) for series in chart.plots[0].series]
                self.assertEqual(values, {"column": [[1200, None], [-2.5, 3]], "bar": [[1]], "pie": [[0.3, 0.7]]}.get(kind, [[1, 2]]))
                self.assertEqual(list(chart.plots[0].categories)[0], "x")

    def test_percentage_cells_keep_their_value_with_plain_numbers(self):
        deck, _ = self.make("## A\n\n```chart column\nWeek,Rate\nfirst,20%\nsecond,0.4\nthird,0\n```")
        chart = next(shape.chart for shape in deck.slides[0].shapes if shape.has_chart)
        self.assertEqual(list(chart.series[0].values), [0.2, 0.4, 0])

    def test_tables(self):
        deck, _ = self.make("## A\n\n| Item | Cost |\n|---|---:|\n| Oven | **24,000** |\n| Van | 1 |")
        table = next(shape.table for shape in deck.slides[0].shapes if shape.has_table)
        self.assertEqual([[cell.text for cell in row.cells] for row in table.rows], [["Item", "Cost"], ["Oven", "24,000"], ["Van", "1"]])
        self.assertEqual(table.cell(1, 1).text_frame.paragraphs[0]._p.pPr.get("algn"), "r")

    def test_pictures(self):
        upright = self.picture((400, 200), "JPEG", exif=b"Exif\0\0II*\0\x08\0\0\0\x01\0\x12\x01\x03\0\x01\0\0\0\x06\0\0\0\0\0\0\0")
        archive = self.zip(a_png=self.picture(), b_jpg=upright, c_webp=self.picture(kind="WEBP"), d_png=self.picture())
        deck, props = self.make("## A\n\n![A blue wall](a.png)\n\n## B\n\n![](img/b.jpg)\n\n## C\n\nWords\n\n![](C.WEBP)", archive)
        self.assertEqual(props["unused_pictures"], ["d.png"])
        shapes = [next(shape for shape in slide.shapes if shape.shape_type == 13) for slide in deck.slides]
        self.assertEqual(shapes[0]._element.nvPicPr.cNvPr.get("descr"), "A blue wall")
        self.assertAlmostEqual(shapes[0].width / shapes[0].height, 4 / 3, places=2)
        self.assertAlmostEqual(shapes[1].width / shapes[1].height, 1 / 2, places=2)                # turned as the camera says
        self.assertEqual(shapes[2].image.content_type, "image/png")
        words = next(shape for shape in deck.slides[2].placeholders if shape.placeholder_format.idx == 1)
        self.assertLessEqual(words.left + words.width, shapes[2].left)
        self.assertIn("is it a.png?", self.stops("pictures.missing", self.make, "![](aa.png)", archive))
        self.stops("pictures.missing", self.make, "![](a.png)")
        self.stops("pictures.online", self.make, "![](https://example.com/a.png)", archive)
        self.stops("pictures.unreadable", self.make, "![](a.png)", self.zip(a_png=b"no"))

    def test_nothing_is_lost_or_leaves_the_slide(self):
        points = "\n".join(f"- {n} {LONG}" for n in range(30))
        table = "| Name | Words |\n|---|---|\n" + "\n".join(f"| row{n} | {LONG} |" for n in range(25))
        code = "```\n" + "\n".join(f"line{n} = {n}" + " " * n + "#" for n in range(60)) + "\n```"
        text = f"## P\n\n{points}\n\n## T\n\nBefore\n\n{table}\n\n## C\n\n{code}\n\n## Both\n\n{points}\n\n|||\n\n{table}"
        for settings in ({}, {"shape": "classic"}):
            with self.subTest(settings):
                deck, props = self.make(text, **settings)
                self.assertEqual(props["divided"], [1, 2, 3, 4])
                self.assertIn("P (2)", [slide.shapes.title.text for slide in deck.slides])
                seen = []
                for slide in deck.slides:
                    boxes = []
                    for shape in slide.shapes:
                        self.assertTrue(shape.left >= 0 and shape.top >= 0 and shape.left + shape.width <= deck.slide_width and shape.top + shape.height <= deck.slide_height)
                        boxes.append((shape.left, shape.top, shape.left + shape.width, shape.top + shape.height))
                        if shape.has_table:
                            seen += [row.cells[0].text for row in list(shape.table.rows)[1:]]
                            self.assertEqual(shape.table.cell(0, 0).text, "Name")
                        elif shape.has_text_frame:
                            seen += [para.text for para in shape.text_frame.paragraphs]
                    for n, a in enumerate(boxes):
                        for b in boxes[n + 1:]:
                            self.assertFalse(a[0] < b[2] - 9 and b[0] < a[2] - 9 and a[1] < b[3] - 9 and b[1] < a[3] - 9, slide.shapes.title.text)
                for n in range(30):
                    self.assertEqual(seen.count(f"{n} {LONG}"), 2)
                self.assertEqual([word for word in seen if word.startswith("line")], [f"line{n} = {n}" + " " * n + "#" for n in range(60)])
                self.assertEqual([seen.count(f"row{n}") for n in range(25)], [2] * 25)

    def test_stops_when_one_paragraph_is_too_long(self):
        self.assertIn("slide 2", self.stops("slides.too-much", self.make, "# A\n\n## B\n\n" + LONG * 30))

    def test_themes(self):
        deck, _ = self.make("# A\n\n## B\n\nx\n\n# C", theme="dark", accent="#fd0", footer="Draft", font="Georgia")
        with zipfile.ZipFile(os.path.join(self.folder, "slides.pptx")) as archive:
            theme = archive.read("ppt/theme/theme1.xml").decode()
        self.assertIn("FFDD00", theme)
        self.assertIn('typeface="Georgia"', theme)
        self.assertEqual(deck.slide_master._element.find(qn("p:clrMap")).get("bg1"), "dk1")
        self.assertEqual([("Draft" in self.words(slide)) for slide in deck.slides], [False, True, True])
        self.stops("setting.invalid", self.make, "x", accent="blue-ish")
        self.assertEqual((look.on("FFDD00"), look.on("257DE0"), look.on("000000")), (look.INK, look.PAPER, look.PAPER))

    def test_a_template_gives_its_look(self):
        own = Presentation()
        own.core_properties.subject = "Earlier meeting"
        own.core_properties.keywords = "Old keywords"
        own.core_properties.comments = "Old comments"
        own.slide_width = Inches(12)
        own.slides.add_slide(own.slide_layouts[0]).shapes.title.text = "Old words"
        own.slide_layouts[1].placeholders[0].left = Inches(1.5)
        path = os.path.join(self.folder, "own.pptx")
        own.save(path)
        deck, props = self.make("# New\n\n## B\n\n- x", template=path)
        self.assertEqual((props["slides"], deck.slide_width, [slide.shapes.title.text for slide in deck.slides]), (2, Inches(12), ["New", "B"]))
        self.assertEqual(deck.slides[1].shapes.title.left, Inches(1.5))
        meta = deck.core_properties
        self.assertEqual((meta.subject, meta.keywords, meta.comments), ("", "", ""))
        with zipfile.ZipFile(os.path.join(self.folder, "slides.pptx")) as archive:
            self.assertFalse(any(b"Old words" in archive.read(name) for name in archive.namelist()))
        self.stops("template.unreadable", self.make, "x", template=self.file("no", "t.pptx"))

    def test_a_template_with_places_for_titles_only(self):
        own = Presentation()
        for layout in own.slide_layouts:
            for shape in list(layout.placeholders):
                if shape.placeholder_format.type not in look.TITLES:
                    shape._element.getparent().remove(shape._element)
        path = os.path.join(self.folder, "titles.pptx")
        own.save(path)
        deck, _ = self.make("# One\n\nFirst words\n\n# Two\n\nSecond words\n\n# Three", template=path)
        self.assertEqual([[shape.text_frame.text for shape in slide.shapes if shape.has_text_frame] for slide in deck.slides], [["One", "First words"], ["Two", "Second words"], ["Three"]])
        for slide in list(deck.slides)[:2]:
            title, words = slide.shapes
            self.assertGreaterEqual(words.top, title.top + title.height)
            self.assertLessEqual(words.top + words.height, deck.slide_height)
        for top, height in ((0.3, 1.2), (1.2, 1.6), (2, 1.6), (2.6, 2), (3.4, 1.6), (3.7, 1.6), (4.6, 2), (5.8, 1.4)):
            with self.subTest(top=top, height=height):
                for layout in own.slide_layouts:
                    for shape in layout.placeholders:
                        shape.left, shape.top, shape.width, shape.height = Inches(0.5), Inches(top), Inches(9), Inches(height)
                own.save(path)
                deck, _ = self.make("# One\n\nFirst\n\nSecond\n\nThird\n\nFourth", template=path)
                self.assertEqual(len(deck.slides), 1)
                title, words = deck.slides[0].shapes
                self.assertEqual(words.text_frame.text.split(), ["First", "Second", "Third", "Fourth"])
                self.assertTrue(words.top >= title.top + title.height or words.top + words.height <= title.top)
                self.assertTrue(0 <= words.top and words.top + words.height <= deck.slide_height)
                deck, _ = self.make("First\n\nSecond\n\nThird\n\nFourth", template=path)
                self.assertEqual(len(deck.slides), 1)
                words, = [shape for shape in deck.slides[0].shapes if shape.has_text_frame and shape.text_frame.text]
                self.assertTrue(0 <= words.top and words.top + words.height <= deck.slide_height)
                self.assertGreater(words.height, Inches(2))

    def test_urdu(self):
        deck, _ = self.make("## منصوبہ\n\n- تین دکانیں\n- Two shops\n\n|||\n\nدوسرا")
        first, second = [shape for shape in deck.slides[0].placeholders if shape.placeholder_format.idx in (1, 2)]
        self.assertEqual([para._p.pPr.get("rtl") for para in first.text_frame.paragraphs], ["1", None])
        self.assertGreater(first.left, second.left)

    def test_the_same_file_every_time(self):
        text, files = "# A\n\n## B\n\n```chart bar\na,b\nx,1\n```", []
        for _ in range(2):
            self.make(text)
            with open(os.path.join(self.folder, "slides.pptx"), "rb") as f:
                files.append(f.read())
        self.assertEqual(*files)

    def test_measuring(self):
        self.assertEqual(len(measure.WIDTHS), 95)
        run = build.Run
        self.assertEqual(measure.lines([run("one two three")], 10, 20), 1)
        self.assertEqual(measure.lines([run("one\vtwo")], 10, 20), 2)
        self.assertGreater(measure.lines([run("w" * 200)], 2, 20), 10)
        self.assertEqual(measure.lines([run("東京" * 10)], 20 * 20 / 72 / 2 + 0.01, 20), 3)

    def test_protocol(self):
        params = {"capability": "document.generate.slides@1", "inputs": {"text": {"path": self.file("# A")}}, "settings": {}, "output_dir": self.folder}
        asked = "".join(json.dumps({"jsonrpc": "2.0", "id": n, "method": method, "params": given}) + "\n"
                        for n, (method, given) in enumerate((("describe", {}), ("invoke", params), ("invoke", params | {"inputs": {"text": {"path": ADAPTER + "x"}}})), 1))
        done = subprocess.run([sys.executable, "-I", ADAPTER], input=asked, capture_output=True, text=True, encoding="utf-8", timeout=120)
        about, made, wrong = map(json.loads, done.stdout.splitlines())
        self.assertEqual(about["result"]["bindings"], ["document.generate.slides@1"])
        self.assertTrue(os.path.isfile(made["result"]["outputs"]["document"]["path"]))
        self.assertEqual(wrong["error"]["data"]["code"], "provider.failed")


if __name__ == "__main__":
    unittest.main()
