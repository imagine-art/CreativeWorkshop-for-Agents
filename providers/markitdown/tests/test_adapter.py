import csv
import datetime
import json
import os
import sys
import tempfile
import unittest
import zipfile
from unittest import mock

import openpyxl
import openpyxl.chart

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
        wb.create_sheet("Other").append(["Private"])
        wb.create_sheet("Other ").append(["Public"])
        wb.save(self.xlsx)

        self.html = os.path.join(self.tmp.name, "page.html")
        with open(self.html, "w", encoding="utf-8") as f:
            f.write("<html><body><h1>Hello</h1><p>World</p></body></html>")

    def tearDown(self):
        self.tmp.cleanup()

    def convert(self, path, to, sheet=""):
        return adapter.invoke({
            "capability": "document.convert.office-format@1",
            "inputs": {"document": {"path": path}},
            "settings": {"to": to, "sheet": sheet},
            "output_dir": self.tmp.name,
        })["outputs"]["document"]["path"]

    def test_a_pipe_inside_a_table_cell_does_not_start_a_new_column(self):
        path = os.path.join(self.tmp.name, "pipes.html")
        with open(path, "w", encoding="utf-8") as f:
            f.write("<table><tr><th>a|b</th><th>c</th></tr><tr><td>1 | 2</td><td>3</td></tr></table>")
        text = adapter._extract_markdown(path)
        self.assertIn("| a\\|b | c |", text)
        self.assertIn("| 1 \\| 2 | 3 |", text)

    def test_a_pipe_in_a_nested_table_is_escaped_only_once(self):
        path = os.path.join(self.tmp.name, "nested.html")
        with open(path, "w", encoding="utf-8") as f:
            f.write(r"<table><tr><th>A</th><th>B</th></tr><tr><td><table><tr><td>a|b</td></tr></table>"
                    r"</td><td>c\|d</td></tr></table>")
        text = adapter._extract_markdown(path)
        self.assertIn(r"a\|b", text)
        self.assertIn(r"c\\\|d", text)

    def test_a_backslash_before_a_pipe_in_code_is_literal(self):
        path = os.path.join(self.tmp.name, "code.html")
        with open(path, "w", encoding="utf-8") as f:
            f.write(r"<table><tr><th>Command</th><th>Text</th></tr>"
                    r"<tr><td><code>a\|b</code></td><td>c\|d</td></tr>"
                    r"<tr><td><table><tr><td><code>e\|f</code></td></tr></table></td><td>g|h</td></tr></table>")
        text = adapter._extract_markdown(path)
        self.assertIn(r"| `a\\|b` | c\\\|d |", text)
        self.assertIn(r"`e\\|f`", text)
        self.assertIn(r"| g\|h |", text)

    def read_word(self, body, notes=""):
        """The Markdown of a Word file with this content, and with a footnote if one is given."""
        path = os.path.join(self.tmp.name, "letter.docx")
        office = "application/vnd.openxmlformats-officedocument.wordprocessingml."
        links = "http://schemas.openxmlformats.org/officeDocument/2006/relationships/"
        space = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'
        relations = '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">{}</Relationships>'
        with zipfile.ZipFile(path, "w") as package:
            package.writestr("[Content_Types].xml", (
                '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
                '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
                f'<Override PartName="/word/document.xml" ContentType="{office}document.main+xml"/>'
                f'<Override PartName="/word/footnotes.xml" ContentType="{office}footnotes+xml"/></Types>'))
            package.writestr("_rels/.rels", relations.format(
                f'<Relationship Id="rId1" Type="{links}officeDocument" Target="word/document.xml"/>'))
            package.writestr("word/_rels/document.xml.rels", relations.format(
                f'<Relationship Id="rId1" Type="{links}footnotes" Target="footnotes.xml"/>'))
            package.writestr("word/document.xml", f"<w:document {space}><w:body><w:p>{body}</w:p></w:body></w:document>")
            package.writestr("word/footnotes.xml", (
                f'<w:footnotes {space}><w:footnote w:id="2"><w:p>{notes}</w:p></w:footnote></w:footnotes>'))
        return adapter._extract_markdown(path).strip()

    @staticmethod
    def words(text):
        return f'<w:r><w:t xml:space="preserve">{text}</w:t></w:r>'

    def field(self, code, text):
        """A field as Word writes the simple ones: all in one element."""
        return f'<w:fldSimple w:instr=" {code} ">{self.words(text)}</w:fldSimple>'

    def long_field(self, code, result):
        """A field as Word writes the others: as marks between which its code and its result stand."""
        begin, separate, end = (f'<w:r><w:fldChar w:fldCharType="{kind}"/></w:r>' for kind in ("begin", "separate", "end"))
        return begin + code + separate + result + end

    def test_word_fields_keep_their_text(self):
        words, field = self.words, self.field
        letter = (words("Dear ") + field("MERGEFIELD Name", "Sara Khan") + words(", you owe ")
                  + field("MERGEFIELD Amount", "Rs 4,500") + words("."))
        self.assertEqual(self.read_word(letter), "Dear Sara Khan, you owe Rs 4,500.")
        self.assertEqual(self.read_word(words("Figure ") + field("SEQ Figure", "1") + words(": Sales")), "Figure 1: Sales")
        nested = f'<w:fldSimple w:instr=" QUOTE ">{words("page ")}{field("PAGE", "7")}</w:fldSimple>'
        self.assertEqual(self.read_word(nested), "page 7")
        note = '<w:r><w:footnoteReference w:id="2"/></w:r>'
        self.assertIn("Printed on 5 May", self.read_word(words("Text") + note, words("Printed on ") + field("DATE", "5 May")))

    def test_word_fields_that_are_links_keep_their_address(self):
        link = self.field("HYPERLINK &quot;https://example.com/a&quot;", "our site")
        self.assertEqual(self.read_word(self.words("See ") + link + self.words(".")), "See [our site](https://example.com/a).")

    def test_a_field_in_the_code_of_another_field_stays_hidden(self):
        def code(text):
            return f"<w:r><w:instrText>{text}</w:instrText></w:r>"

        after = self.words(" on ") + self.field("DATE", "5 May")
        for way, inner in (("simple", self.field("MERGEFIELD Paid", "secret")),
                           ("long", self.long_field(code(" MERGEFIELD Paid "), self.words("secret"))),
                           ("long in long", self.long_field(code(" QUOTE ") + self.long_field(code(" PAGE "), self.words("7")),
                                                            self.words("secret")))):
            with self.subTest(way):
                condition = code(" IF ") + inner + code(' = "1" "paid" "due" ')
                self.assertEqual(self.read_word(self.long_field(condition, self.words("due")) + after), "due on 5 May")
        quoted = self.long_field(code(" QUOTE "), self.words("page ") + self.long_field(code(" PAGE "), self.words("7")))
        self.assertEqual(self.read_word(quoted), "page 7")       # in the result of another field it shows

    def test_a_field_that_never_ends_hides_nothing(self):
        begin = '<w:r><w:fldChar w:fldCharType="begin"/></w:r><w:r><w:instrText> IF </w:instrText></w:r>'
        whole = self.long_field("<w:r><w:instrText> PAGE </w:instrText></w:r>", self.words("7"))
        text = self.words("Before ") + begin + self.words("after ") + whole + self.field("DATE", " May")
        self.assertEqual(self.read_word(text), "Before after 7 May")

    def test_word_text_with_a_direction_or_a_reading_is_kept(self):
        for name in ("bdo", "dir"):
            with self.subTest(name):
                marked = f'<w:{name} w:val="rtl">{self.words("\u0633\u0644\u0627\u0645")}</w:{name}>'
                self.assertEqual(self.read_word(self.words("Greeting: ") + marked), "Greeting: \u0633\u0644\u0627\u0645")
        ruby = (f'<w:r><w:ruby><w:rt>{self.words("\u304b\u3093\u3058")}</w:rt>'
                f'<w:rubyBase>{self.words("\u6f22\u5b57")}</w:rubyBase></w:ruby></w:r>')
        self.assertEqual(self.read_word(ruby + self.words(" test")), "\u6f22\u5b57(\u304b\u3093\u3058) test")

    def test_exports_only_the_selected_sheet(self):
        for sheet, included, excluded in [("", "Banner", "Private"), ("Other", "Private", "Banner"),
                                          ("Other ", "Public", "Private")]:
            with open(self.convert(self.xlsx, "md", sheet), encoding="utf-8") as f:
                text = f.read()
            self.assertIn(included, text)
            self.assertNotIn(excluded, text)
        with self.assertRaisesRegex(KeyError, "Missing"):
            self.convert(self.xlsx, "csv", "Missing")
        self.assertIn("Private", adapter._extract_markdown(self.xlsx))

    def test_formulas_nobody_calculated_are_not_taken_for_empty_cells(self):
        path = os.path.join(self.tmp.name, "formulas.xlsx")
        wb = openpyxl.Workbook()
        wb.active.append(["Item", "Total"])
        wb.active.append(["Tea", "=2*3"])
        wb.active.append(["Sum", "=SUM(B2:B2)"])
        wb.active.append(["None", None])
        wb.save(path)

        def rows():
            with open(self.convert(path, "csv"), encoding="utf-8", newline="") as f:
                return list(csv.reader(f))

        self.assertEqual(rows(), [["Item", "Total"], ["Tea", "=2*3"], ["Sum", "=SUM(B2:B2)"], ["None", ""]])
        self.assertIn("| Sum | =SUM(B2:B2) |", adapter._extract_markdown(path))

        # as Excel writes them: with a result, and marked as text when that is empty
        with zipfile.ZipFile(path) as source:
            files = {name: source.read(name) for name in source.namelist()}
        sheet = files["xl/worksheets/sheet1.xml"].decode()
        self.assertEqual(sheet.count("</f><v"), 2)
        sheet = sheet.replace('<c r="B3"', '<c r="B3" t="str"').replace("<f>2*3</f><v></v>", "<f>2*3</f><v>6</v>").replace("<f>2*3</f><v />", "<f>2*3</f><v>6</v>")
        with zipfile.ZipFile(path, "w") as target:
            for name, data in files.items():
                target.writestr(name, sheet if name == "xl/worksheets/sheet1.xml" else data)
        self.assertEqual(rows(), [["Item", "Total"], ["Tea", "6"], ["Sum", ""], ["None", ""]])

        # Row and cell references can be omitted, and a text formula can lack its value element.
        sheet = ('<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>'
                 '<row><c><f>1+1</f><v/></c><c r="C1" t="str"><f>"tea"</f></c>'
                 '<c t="str"><f>""</f><v/></c><c><v>5</v></c></row>'
                 '<row><c><f>2+2</f></c></row></sheetData></worksheet>')
        with zipfile.ZipFile(path, "w") as target:
            for name, data in files.items():
                target.writestr(name, sheet if name == "xl/worksheets/sheet1.xml" else data)
        self.assertEqual(rows(), [["=1+1", "", '="tea"', "", "5"], ["=2+2", "", "", "", ""]])
        self.assertIn('="tea"', adapter._extract_markdown(path))

        # groups that share a formula, and formulas that openpyxl refuses
        for cells, expected in (('<c r="A1"><f t="shared" ref="A1:A2" si="0">B1+1</f></c>|<c r="A2"><f t="shared" si="0"/></c>', ["=B1+1", "=B2+1"]),
                                ('<c r="A1"><f t="shared" ref="A1:A2" si="0">"abc</f></c>|<c r="A2"><f t="shared" si="0"/></c>', ['="abc', '="abc']),
                                ('<c r="B2"><f t="shared" ref="A1:B2" si="0">A1+1</f><v>1</v></c>|<c r="A1"><f t="shared" si="0"/></c>', None),
                                ('<c r="A1"><f t="shared" ref="A1:A2" si="0">A0+1</f><v>1</v></c>|<c r="A2"><f>1+1</f></c>', ["1", "=1+1"]),
                                ('<c r="A1"><f t="dataTable" r1="B1"/></c>|<c r="A2"><f/></c><c r="B2"><v>3</v></c>', None)):
            sheet = ('<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData><row r="1">'
                     + cells.replace("|", '</row><row r="2">') + "</row></sheetData></worksheet>")
            with zipfile.ZipFile(path, "w") as target:
                for name, data in files.items():
                    target.writestr(name, sheet if name == "xl/worksheets/sheet1.xml" else data)
            with self.subTest(cells=cells):
                got = rows()
                if expected:
                    self.assertEqual([row[0] for row in got], expected)
                else:
                    self.assertTrue(got)

    def test_reads_cells_outside_a_stale_sheet_size(self):
        path = os.path.join(self.tmp.name, "stale.xlsx")
        with zipfile.ZipFile(self.xlsx) as source, zipfile.ZipFile(path, "w") as target:
            for name in source.namelist():
                data = source.read(name)
                if name.endswith("sheet1.xml"):
                    data = data.replace(b'<dimension ref="A1:B3"', b'<dimension ref="A1"')
                target.writestr(name, data)
        _, rows = adapter._load_tabular(path)
        self.assertEqual(rows, [["Name", "Cost"], ["Banner", 25], ["Icon", 5]])
        self.assertIn("| Banner | 25 |", adapter._extract_markdown(path))

    def test_markdown_keeps_its_letters_in_any_encoding(self):
        text = "# Caf\u00e9 \u2013 men\u00fc\n"
        path = os.path.join(self.tmp.name, "menu.md")
        for encoding in ("utf-8", "utf-8-sig", "utf-16", "cp1252"):
            with self.subTest(encoding):
                with open(path, "wb") as f:
                    f.write(text.replace("\n", "\r\n").encode(encoding))
                self.assertEqual(adapter._extract_markdown(path), text)

    def test_tabular_conversion_does_not_change_or_drop_cells(self):
        path = os.path.join(self.tmp.name, "table.csv")
        with open(path, "w", encoding="utf-8") as f:
            f.write("a,a\n=1+2,3\n")
        _, rows = adapter._load_tabular(self.convert(path, "xlsx"))
        self.assertEqual(rows[1], ["=1+2", "3"])
        with self.assertRaisesRegex(ValueError, "column"):
            self.convert(path, "json")
        with open(path, "w", encoding="utf-8") as f:
            f.write("a,b\n1,2,3\n")
        with self.assertRaisesRegex(ValueError, "column"):
            self.convert(path, "json")

    def test_header_only_table_exports_no_json_rows(self):
        path = os.path.join(self.tmp.name, "header.csv")
        with open(path, "w", encoding="utf-8") as f:
            f.write("a,b\n")
        with open(self.convert(path, "json"), encoding="utf-8") as f:
            self.assertEqual(json.load(f)["rows"], [])

    def test_xlsx_rejects_oversized_cells_without_truncating_literals(self):
        path = os.path.join(self.tmp.name, "long.csv")
        literal = "=" + "x" * 32766
        with open(path, "w", encoding="utf-8") as f:
            f.write("id,text\n1," + literal + "x")
        with self.assertRaisesRegex(ValueError, "B2"):
            self.convert(path, "xlsx")
        with open(path, "w", encoding="utf-8") as f:
            f.write("id,text\n1," + literal)
        _, rows = adapter._load_tabular(self.convert(path, "xlsx"))
        self.assertEqual(rows[1][1], literal)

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

    def test_skips_chart_sheets(self):
        path = os.path.join(self.tmp.name, "chart.xlsx")
        wb = openpyxl.load_workbook(self.xlsx)
        chart = openpyxl.chart.BarChart()
        chart.add_data(openpyxl.chart.Reference(wb["Items"], min_col=2, min_row=2, max_row=3))
        wb.create_chartsheet("Chart", 0).add_chart(chart)
        wb.save(path)
        self.assertIn("Banner", adapter._extract_markdown(path))
        with open(self.convert(path, "csv"), encoding="utf-8") as f:
            self.assertIn("Banner", f.read())
        with self.assertRaisesRegex(ValueError, "chart sheet"):
            self.convert(path, "csv", "Chart")

    def test_names_the_encoding_of_a_csv_that_is_not_utf8(self):
        path = os.path.join(self.tmp.name, "latin.csv")
        with open(path, "wb") as f:
            f.write("name\nJos\u00e9\n".encode("cp1252"))
        with self.assertRaisesRegex(ValueError, "not UTF-8"):
            self.convert(path, "json")

    def csv(self, data):
        path = os.path.join(self.tmp.name, "given.csv")
        with open(path, "wb") as f:
            f.write(data if isinstance(data, bytes) else data.encode("utf-8"))
        return path

    def text(self, path, to):
        with open(self.convert(path, to), encoding="utf-8", newline="") as f:
            return f.read()

    def test_long_durations_look_like_they_do_in_the_sheet(self):
        hour = datetime.timedelta(hours=1)
        path = os.path.join(self.tmp.name, "hours.xlsx")
        wb = openpyxl.Workbook()
        for row in (["task", "time"], ["edit", 30 * hour], ["review", hour / 2], ["cut", datetime.timedelta(milliseconds=1500)]):
            wb.active.append(row)
        wb.save(path)
        self.assertEqual(self.text(path, "csv"),
                         "task,time\r\nedit,30:00:00\r\nreview,0:30:00\r\ncut,0:00:01.500\r\n")
        self.assertEqual(json.loads(self.text(path, "json"))["rows"][0]["time"], "30:00:00")
        self.assertIn("| edit | 30:00:00 |", self.text(path, "md"))
        self.assertIn("edit\t30:00:00", self.text(path, "txt"))
        self.assertEqual(adapter._load_tabular(self.convert(path, "xlsx"))[1][1], ["edit", 30 * hour])
        self.assertEqual(adapter._shown(-hour), "-1:00:00")

    def test_reads_a_csv_whatever_separates_its_columns(self):
        want = [["Name", "Price"], ["Caf\u00e9", "1,50"], ["Tea", "2,00"]]
        plain = "Name;Price\r\nCaf\u00e9;1,50\r\nTea;2,00\r\n"
        for name, data in (
            ("semicolons", plain),
            ("tabs", plain.replace(";", "\t")),
            ("commas", 'Name,Price\nCaf\u00e9,"1,50"\nTea,"2,00"\n'),
            ("named for Excel", "sep=;\r\n" + plain),
            ("Unicode Text from Excel", plain.replace(";", "\t").encode("utf-16")),
        ):
            with self.subTest(name):
                path = self.csv(data)
                self.assertEqual(adapter._load_tabular(path)[1], want)
                self.assertEqual(json.loads(self.text(path, "json"))["rows"][0], {"Name": "Caf\u00e9", "Price": "1,50"})
                self.assertIn("| Tea | 2,00 |", self.text(path, "md"))
                self.assertIn("| Tea | 2,00 |", adapter._extract_markdown(path))
                self.assertEqual(adapter._load_tabular(self.convert(path, "xlsx"))[1], want)

    def test_a_csv_cell_can_hold_a_long_text(self):
        article = "word " * 40000
        path = self.csv(f'title,body\nA,"{article}"\n')
        self.assertEqual(json.loads(self.text(path, "json"))["rows"], [{"title": "A", "body": article}])
        self.assertIn(article, adapter._extract_markdown(path))
        with self.assertRaisesRegex(ValueError, "Cell B2 exceeds the XLSX limit"):
            self.convert(path, "xlsx")

    def test_other_separators_inside_the_text_do_not_split_it(self):
        for data, want in (
            ("a,b\nx;y,1\nz,2\n", [["a", "b"], ["x;y", "1"], ["z", "2"]]),
            ("a;b,c\n1;2,3\n", [["a;b", "c"], ["1;2", "3"]]),
            ("note\nfirst; second\nthird\n", [["note"], ["first; second"], ["third"]]),
            ("a,b,c\n1,2\n", [["a", "b", "c"], ["1", "2"]]),
            ("only\n", [["only"]]),
            ("", []),
        ):
            with self.subTest(data):
                self.assertEqual(adapter._load_tabular(self.csv(data))[1], want)

    def test_empty_rows_and_missing_cells_in_json(self):
        rows = json.loads(self.text(self.csv("a,b,\n1,2,3\n\n4\n\n"), "json"))["rows"]
        self.assertEqual(rows, [{"a": "1", "b": "2", "col_2": "3"}, {"a": "4", "b": None, "col_2": None}])

        path = os.path.join(self.tmp.name, "gaps.xlsx")
        wb = openpyxl.Workbook()
        for row in (["a", "b"], [1, None], [None, None], [0, False]):
            wb.active.append(row)
        wb.active["A9"].font = openpyxl.styles.Font(bold=True)      # styled but empty, so the sheet reaches row 9
        wb.save(path)
        self.assertEqual(json.loads(self.text(path, "json"))["rows"], [{"a": 1, "b": None}, {"a": 0, "b": False}])

    def test_a_line_break_in_a_cell_does_not_break_its_row(self):
        path = self.csv('a,b\r\n"one\r\ntwo\rthree","x|y\tz"\r\n')
        self.assertEqual(self.text(path, "md"), "| a | b |\n| --- | --- |\n| one two three | x\\|y\tz |\n")
        self.assertEqual(self.text(path, "txt"), "a\tb\none two three\tx|y z\n")
        self.assertEqual(json.loads(self.text(path, "json"))["rows"][0]["a"], "one\r\ntwo\rthree")      # JSON can hold it

    def test_dates_have_a_time_only_where_the_sheet_shows_one(self):
        midnight, morning = datetime.datetime(2026, 1, 2), datetime.datetime(2026, 1, 2, 9, 30)
        cases = [("yyyy-mm-dd", midnight, "2026-01-02"), ("dd/mm/yyyy", midnight, "2026-01-02"), ("mmm-yy", midnight, "2026-01-02"),
                 ("[$-409]d\\-mmm\\-yy;@", midnight, "2026-01-02"), ("yyyy-mm-dd h:mm", midnight, "2026-01-02 00:00:00"),
                 ("yyyy-mm-dd h:mm", morning, "2026-01-02 09:30:00"), ("yyyy-mm-dd", morning, "2026-01-02 09:30:00"),
                 ("h:mm", datetime.time(9, 30), "09:30:00"), ("0.00", 2.5, "2.5"), ("General", "2026-01-02 00:00:00", "2026-01-02 00:00:00")]
        cases += [(shown, midnight, "2026-01-02") for shown in (
            "mmm", "mmmm", "YYYY-MM-DD", "DD/MM/YYYY", "[White]yyyy-mm-dd", "[$-es-ES]dd/mm/yyyy", '[$-F800]dddd\\,\\ mmmm\\ dd\\,\\ yyyy',
            'd" this day "mmm', 'yyyy"\u5e74"m"\u6708"d"\u65e5"', "m/d/yy;@")]
        cases += [(shown, midnight, "2026-01-02 00:00:00") for shown in (
            'yyyy "at;" hh:mm', "yyyy-MM-dd HH:mm", "DD.MM.YYYY HH:MM:SS", "m/d/yy h:mm", "yyyy-mm-dd AM/PM", "yyyy\\-mm\\-dd\\THH:MM",
            'yyyy"\u5e74"m"\u6708"d"\u65e5" H"\u65f6"')]
        book = openpyxl.Workbook()
        for row, (number_format, value, _) in enumerate(cases, 1):
            cell = book.active.cell(row, 2, value)      # the first column stays empty
            cell.number_format = number_format
        path = os.path.join(self.tmp.name, "dates.xlsx")
        book.save(path)
        with open(self.convert(path, "csv"), encoding="utf-8", newline="") as f:
            self.assertEqual([row[1] for row in csv.reader(f)], [text for _, _, text in cases])
        self.assertIn("|  | 2026-01-02 |", self.text(path, "md"))
        copied = openpyxl.load_workbook(self.convert(path, "xlsx")).active
        self.assertEqual([copied.cell(row, 2).value for row in range(1, len(cases) + 1)], [value for _, value, _ in cases])

    def read_pdf(self, *lines):
        """Read a page with lines, each as (x, y, letters from left to right).

        A letter can be a pair, of the name that the font has for its shape and a note that says which letter it is.
        """
        codes, draw = {}, []
        for x, y, line in lines:
            draw.append(f"BT /F1 10 Tf {x} {y} Td")
            for letter in line:
                name, note = letter if isinstance(letter, tuple) else (letter, "")
                show = f"<{codes.setdefault(name, len(codes) + 65):02x}> Tj"
                draw.append(f"/Span<</ActualText<FEFF{ord(note):04X}>>>BDC {show} EMC" if note else show)
            draw.append("ET")
        names = "\n".join(f"<{code:02x}> <{ord(name):04x}>" for name, code in codes.items())
        letters = ("/CIDInit /ProcSet findresource begin 12 dict begin begincmap\n"
                   "1 begincodespacerange <00> <ff> endcodespacerange\n"
                   f"{len(codes)} beginbfchar\n{names}\nendbfchar\nendcmap end end")
        content = "\n".join(draw)
        objects = [
            "<</Type/Catalog/Pages 2 0 R>>", "<</Type/Pages/Kids[3 0 R]/Count 1>>",
            "<</Type/Page/Parent 2 0 R/MediaBox[0 0 400 400]/Contents 4 0 R/Resources<</Font<</F1 5 0 R>>>>>>",
            f"<</Length {len(content)}>>stream\n{content}\nendstream",
            "<</Type/Font/Subtype/Type1/BaseFont/Letters/FirstChar 0/LastChar 255"
            f"/Widths[{'600 ' * 256}]/ToUnicode 6 0 R>>",
            f"<</Length {len(letters)}>>stream\n{letters}\nendstream"]
        path = os.path.join(self.tmp.name, "letters.pdf")
        with open(path, "w", encoding="ascii", newline="\n") as f:
            f.write("%PDF-1.7\n" + "".join(f"{n} 0 obj\n{body}\nendobj\n" for n, body in enumerate(objects, 1))
                    + "trailer\n<</Root 1 0 R/Size 7>>\n%%EOF")
        return [line for line in self.text(path, "md").splitlines() if line.strip()]

    def test_reads_arabic_urdu_and_hebrew_pdfs_from_the_right(self):
        for shown, read in (
            ("یلع دمحم", "محمد علی"),
            ("2024 رہش", "شہر 2024"),
            ("%12.5 ناخ Office 15 دمحم", "محمد Office 15 خان 12.5%"),
            ("Word (2019) םלוע םולש", "שלום עולם Word (2019)"),
            ("(250) םולש", "שלום (250)"),
            ("ﯽﻠﻋ", "علی"),
            ("The word יל is short.", "The word לי is short."),
        ):
            with self.subTest(read=read):
                self.assertEqual(self.read_pdf((40, 200, shown)), [read])

    def test_uses_the_notes_about_letters_that_a_font_puts_together(self):
        self.assertEqual(self.read_pdf((40, 200, ["د", "م", "ح", ("\x01", "م")])), ["محمد"])

    def test_letters_drawn_twice_to_look_bold_are_read_once(self):
        self.assertEqual(self.read_pdf((40, 200, "ناخ 11"), (40.3, 200, "ناخ 11")), ["11 خان"])
        self.assertEqual(self.read_pdf((40, 200, "ةغللا"), (41, 199, "ةغللا")), ["اللغة"])

    def test_columns_that_are_not_level_stay_apart(self):
        lines = [(x, 300 - lower - 12 * i, line) for x, lower, line in ((40, 0, "The first"), (150, 4, "The second"),
                                                                        (270, 8, "ניצ םולש")) for i in range(5)]
        self.assertCountEqual(self.read_pdf(*lines), ["The first", "The second", "שלום צינ"] * 5)

    def test_a_page_that_cannot_be_read_again_keeps_its_text(self):
        with mock.patch.object(adapter, "_pages_of_letters", side_effect=IndexError("broken page box")):
            self.assertEqual("".join(self.read_pdf((40, 200, "םולש"))), "םולש")

    def test_reads_right_to_left_columns_and_tables_from_the_right(self):
        words = ["ناخ دمحم"] * 3
        columns = [(200, 200 - 12 * i, line + " 1") for i, line in enumerate(words)] + [
            (40, 200 - 12 * i, line + " 2") for i, line in enumerate(words)]
        self.assertEqual(self.read_pdf(*columns), ["1 محمد خان"] * 3 + ["2 محمد خان"] * 3)
        cells = ((40, "ج"), (140, "ب"), (240, "ا"))
        rows = [(x, 200 - 20 * i, f"{i}{letter}") for i in range(3) for x, letter in cells]
        table = self.read_pdf(*rows)
        self.assertEqual([cell.strip() for cell in table[0].strip("|").split("|")], ["ا0", "ب0", "ج0"])

    def test_reads_utf16_html_without_a_byte_order_mark(self):
        path = os.path.join(self.tmp.name, "wide.html")
        with open(path, "wb") as f:
            f.write("<html><body><h1>Hello</h1></body></html>".encode("utf-16-le"))
        with open(self.convert(path, "md"), encoding="utf-8") as f:
            self.assertEqual(f.read(), "# Hello\n")


if __name__ == "__main__":
    unittest.main()
