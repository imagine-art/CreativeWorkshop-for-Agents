"""Provider tests for charts, run inside the tool's own environment.

    .cw/envs/matplotlib/bin/python -I providers/matplotlib/tests/test_adapter.py
"""
import datetime
import json
import os
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(os.path.dirname(HERE), "src")
sys.path.insert(0, SRC)
import adapter  # noqa: E402,F401  sets up the folder for the font list
import chart  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import colors  # noqa: E402
from table import Stop, Table, number  # noqa: E402

SALES = "Region,2024,2025\nNorth,12,14\nSouth,9,8\nEast,15,16\n"


class Files(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name

    def file(self, text, encoding="utf-8"):
        path = os.path.join(self.folder, "table.csv")
        with open(path, "wb") as f:
            f.write(text if isinstance(text, bytes) else text.encode(encoding))
        return path

    def stops(self, code, call, *args, **kwargs):
        with self.assertRaises(Stop) as caught:
            call(*args, **kwargs)
        self.assertEqual(caught.exception.code, code)
        self.assertTrue(caught.exception.fix)
        return str(caught.exception) + " " + caught.exception.fix


class TableTests(Files):
    def table(self, text, columns="", **kwargs):
        return Table(self.file(text, **kwargs), columns)

    def test_numbers_as_people_write_them(self):
        for cell, value in {"1,234.5": 1234.5, "$1,200": 1200, "-$5": -5, "$-5": -5, "42%": 42, "(80)": -80, "€ 3": 3, "3 €": 3, "\u22127": -7,
                            "1 200": 1200, "1'200": 1200, "1e3": 1000, ".5": 0.5, "+4": 4}.items():
            with self.subTest(cell):
                self.assertEqual(number(cell), value)
        self.assertEqual(number("1.234,5", comma=True), 1234.5)
        self.assertIsNone(number("n/a"))
        for cell in ("ten", "3 apples", "2026-01-01", "(5", "1e999"):
            with self.subTest(cell), self.assertRaises(ValueError):
                number(cell)

    def test_decimal_commas_are_recognised(self):
        self.assertEqual(self.table("a;b\nx;3,5\ny;1.200,25\n").series["b"], [3.5, 1200.25])
        self.assertEqual(self.table("a;b\nx;1,250\ny;0,125\n").series["b"], [1.25, 0.125])
        self.assertEqual(self.table('a,b\nx,"1,250"\ny,"2,000"\n').series["b"], [1250, 2000])
        self.assertEqual(self.table("a;b\nx;1,250.5\ny;2.5\n").series["b"], [1250.5, 2.5])

    def test_separators_and_encodings(self):
        for separator in ",;\t|":
            with self.subTest(separator):
                self.assertEqual(self.table(f"a{separator}b\nx{separator}1\ny{separator}2\n").series, {"b": [1, 2]})
        self.assertEqual(self.table("a,b\nZürich,1\n", encoding="utf-16").names, ["Zürich"])
        self.assertEqual(self.table("a,b\nZürich,1\n", encoding="utf-8-sig").heading, "a")
        self.stops("table.encoding", self.table, "a,b\nZürich,1\n", encoding="latin-1")
        self.stops("table.not-csv", self.table, b"PK\x03\x04")
        self.assertEqual(self.table("PKR,USD\n280,1\n560,2\n").series, {"USD": [1, 2]})

    def test_a_number_never_changes_its_size(self):
        both = self.stops("table.mixed-numbers", self.table, "a;b\nx;1.20\ny;2,30\n")
        self.assertTrue("1.20" in both and "2,30" in both)
        self.assertEqual(self.table("a;b;c\nx;1.20;2,30\ny;3.40;4,50\n").series, {"b": [1.2, 3.4], "c": [2.3, 4.5]})
        self.assertEqual(self.table("a;b\nx;0.125\ny;1.250\n").series["b"], [0.125, 1.25])
        self.assertEqual(self.table("a;b\n31.12.2025;1.5\n31.01.2026;2.5\n").series["b"], [1.5, 2.5])
        self.assertEqual(self.table('a,b\nx,"12,34,567"\n').series["b"], [1234567])
        for cell, comma in (("1.20", True), ("2,30", False), ("1.2.3", True), ("1,2,3", False), ("1,234.5", True)):
            with self.subTest(cell), self.assertRaises(ValueError):
                number(cell, comma)
        self.stops("table.not-numbers", self.table, "Tea;1,5.2\nCoffee;9\n")

    def test_says_how_it_read_a_number_that_could_be_two(self):
        self.assertEqual(self.table("a;b\nx;1,250\ny;2,000\n").unsure, {"1,250": 1.25})
        self.assertEqual(self.table("a;b;c\nx;1,250;0,5\n").unsure, {})
        self.assertEqual(self.table('a,b\nx,"1,250"\n').unsure, {})

    def test_headings(self):
        self.assertEqual(list(self.table(SALES).series), ["2024", "2025"])
        self.assertEqual(self.table("Tea,4\nCoffee,9\n").names, ["Tea", "Coffee"])
        self.assertEqual(self.table(",1,2\nx,3,4\n").names, ["x"])
        self.assertEqual(self.table("Tea,1950\nCoffee,2000\n").names, ["Tea", "Coffee"])
        self.assertEqual(len(self.table("a,b,b\nx,1,2\n").series), 2)

    def test_gaps_words_and_units(self):
        table = self.table("Item,Price,Colour,Kilos\nPear,$1,green,2\nPlum,$3,blue,\n")
        self.assertEqual(table.series, {"Price": [1, 3], "Kilos": [2, None]})
        self.assertEqual((table.skipped, table.unit), (["Colour"], ""))
        self.assertEqual(self.table("a,b\nx,10%\ny,20%\n").unit, "%")

    def test_dates_and_numbers_in_the_first_column(self):
        self.assertTrue(self.table("d,n\n2026-01-01,1\n2026-03-01,2\n").dates)
        self.assertEqual(self.table("y,n\n2001,1\n2005,2\n").axis, [2001, 2005])
        self.assertIsNone(self.table("a,n\nx,1\n3,2\n").axis)

    def axis(self, *cells):
        return self.table("when,n\n" + "".join(f'"{cell}",{i}\n' for i, cell in enumerate(cells))).axis

    def test_times_and_dates_as_spreadsheets_and_logs_write_them(self):
        half_past_two = datetime.datetime(2026, 3, 15, 14, 30)
        for cell in ("2026-03-15 14:30", "2026-03-15T14:30:00", "2026-03-15T14:30:00.000Z", "2026-03-15 14:30:00+01:00",
                     "2026/03/15 14:30", "3/15/2026 2:30 PM", "15/03/2026 14:30", "15.3.2026 14:30", "Mar 15, 2026, 2:30 pm"):
            with self.subTest(cell):
                self.assertEqual(self.axis(cell), [half_past_two])
        for cell in ("3/15/2026", "15/3/2026", "15.03.2026", "15 Mar 2026", "15-Mar-2026", "March 15, 2026"):
            with self.subTest(cell):
                self.assertEqual(self.axis(cell), [datetime.datetime(2026, 3, 15)])
        self.assertEqual(self.axis("12/15/2026 12:05 AM"), [datetime.datetime(2026, 12, 15, 0, 5)])
        for cell in ("2026-03-15 25:00", "3/15/2026 14:30 PM", "2026-03-15 lunch"):
            with self.subTest(cell):
                self.assertIsNone(self.axis(cell))

    def test_one_date_settles_the_order_of_day_and_month_for_the_others(self):
        self.assertEqual(self.axis("3/4/2026", "3/15/2026"), [datetime.datetime(2026, 3, 4), datetime.datetime(2026, 3, 15)])
        self.assertEqual(self.axis("3/4/2026", "15/4/2026"), [datetime.datetime(2026, 4, 3), datetime.datetime(2026, 4, 15)])
        self.assertIsNone(self.axis("3/4/2026", "3/5/2026"))

    def test_times_keep_their_distance_when_the_clock_changes(self):
        first, second = self.axis("2026-03-29T01:30:00+01:00", "2026-03-29T03:30:00+02:00")
        self.assertEqual(second - first, datetime.timedelta(hours=1))

    def test_chooses_columns(self):
        self.assertEqual(list(self.table(SALES, "2025").series), ["2025"])
        self.assertIn("2024, 2025", self.stops("setting.invalid", self.table, SALES, "2030"))
        self.assertIn("'red'", self.stops("table.not-numbers", self.table, "a,b,c\nx,1,red\n", "c"))

    def test_says_what_is_wrong_with_a_table(self):
        for code, text in (("table.one-column", "a\nb\n"), ("table.one-column", ""), ("table.empty", "a,b\n"), ("table.no-numbers", "a,b\nx,red\n")):
            with self.subTest(code), self.assertRaises(Stop) as caught:
                self.table(text)
            self.assertEqual(caught.exception.code, code)


class ChartTests(Files):
    def chart(self, text, **settings):
        made = chart.Chart(Table(self.file(text)), settings)
        self.addCleanup(chart.plt.close, made.figure)
        made.draw(settings.get("title", ""), settings.get("note", ""), False, os.path.join(self.folder, "x.svg"))
        return made

    def write(self, text, **settings):
        result = chart.write(self.file(text), settings, self.folder)["vector"]
        with open(result["path"], encoding="utf-8") as f:
            return f.read(), result["props"]

    def test_picks_a_type_that_suits_the_table(self):
        rows = "\n".join(f"Name {i},{i + 1}" for i in range(20))
        for kind, text in {"column": SALES, "line": "y,n\n2001,1\n2002,2\n2003,5\n", "bar": "a,n\n" + rows}.items():
            with self.subTest(kind):
                self.assertEqual(self.chart(text).kind, kind)

    def test_columns_have_the_height_of_their_numbers(self):
        drawn = self.chart("a,b\nx,2\ny,-3\nz,\n", type="column").axes.patches
        self.assertEqual([p.get_height() for p in drawn], [2, -3, 0])
        self.assertEqual([p.get_y() for p in drawn], [0, 0, 0])

    def read_back(self, svg):
        """(the words of the drawing, the heights of its columns in pixels)"""
        root = ET.fromstring(svg, ET.XMLParser(target=ET.TreeBuilder(insert_comments=True)))
        words = [node.text.strip() for node in root.iter(ET.Comment)]
        heights = []
        for path in root.iter("{http://www.w3.org/2000/svg}path"):
            if path.get("clip-path") and path.get("d").rstrip().endswith("z"):
                ys = [float(y) for y in path.get("d").replace("M", " ").replace("L", " ").replace("z", " ").split()[1::2]]
                heights.append(max(ys) - min(ys))
        return words, heights

    def test_small_and_close_numbers_in_the_picture(self):
        for cells, labels in {("0.001", "0.002", "0.004"): None, ("1.234", "1.235", "1.3"): ["1.234", "1.235", "1.300"], ("12.5", "13", "14.25"): ["12.50", "13.00", "14.25"],
                              ("1000000", "1000001", "1000003"): ["1,000,000", "1,000,001", "1,000,003"]}.items():
            with self.subTest(cells):
                svg, _ = self.write("a,rate\n" + "".join(f"n{i},{cell}\n" for i, cell in enumerate(cells)), type="column")
                words, heights = self.read_back(svg)
                for label in labels or cells:
                    self.assertIn(label, words)
                self.assertEqual(len(heights), 3)
                for height, cell in zip(heights, cells):
                    self.assertAlmostEqual(height / heights[0], float(cell) / float(cells[0]), places=3)

    def test_every_tick_has_its_own_number(self):
        for numbers in ((0.001, 0.002, 0.004), (0.00001, 0.00003, 0.00002), (100.001, 100.002, 100.004), (1000001, 1000002, 1000004), (12000, 15000, 90000), (-0.002, 0.001, 0.003)):
            with self.subTest(numbers):
                made = self.chart("year,n\n" + "".join(f"{2001 + i},{n:f}\n" for i, n in enumerate(numbers)), type="line")
                axis = made.axes.yaxis
                for value, words in zip(axis.get_majorticklocs(), [label.get_text() for label in axis.get_ticklabels()]):
                    size = {"K": 1e3, "M": 1e6}.get(words[-1], 1)
                    self.assertAlmostEqual(float(words.rstrip("KM").replace(",", "").replace("\u2212", "-")) * size, value, places=9)

    def test_bars_start_at_zero(self):
        made = self.chart("a,b\nx,1000\ny,1001\n", type="column")
        self.assertLessEqual(made.axes.get_ylim()[0], 0)

    def test_series_stand_side_by_side_without_overlap(self):
        spans = sorted((p.get_x(), p.get_x() + p.get_width()) for p in self.chart(SALES).axes.patches)
        self.assertEqual(len(spans), 6)
        self.assertTrue(all(a[1] <= b[0] + 1e-9 for a, b in zip(spans, spans[1:])))

    def test_stacks_sums_and_shares(self):
        tops = [p.get_y() + p.get_height() for p in self.chart(SALES, stack="sum").axes.patches[3:]]
        self.assertEqual(tops, [26, 17, 31])
        parts = [p.get_height() for p in self.chart("a,b,c\nx,1,3\ny,0,0\n", stack="share").axes.patches]
        self.assertEqual(parts, [25, 0, 75, 0])

    def test_gaps_stay_gaps_in_a_line(self):
        made = self.chart("y,n\n2001,1\n2002,\n2003,5\n2004,6\n", type="line")
        line, alone = made.axes.lines[:2]
        self.assertTrue(np.isnan(line.get_ydata()[1]))
        self.assertEqual(list(alone.get_ydata()), [1])          # one value between gaps gets a dot

    def test_dates_keep_their_distance(self):
        x = self.chart("d,n\n2026-01-01,1\n2026-01-02,2\n2026-03-01,3\n").axes.lines[0].get_xdata(orig=False)
        self.assertEqual([x[1] - x[0], x[2] - x[1]], [1, 58])

    def test_a_log_with_many_times_becomes_a_line(self):
        start = datetime.datetime(2026, 3, 1)
        rows = "".join(f"{start + datetime.timedelta(minutes=15 * i)},{i % 7}\n" for i in range(96))
        made = self.chart("time,temperature\n" + rows)
        self.assertEqual(made.kind, "line")
        x = made.axes.lines[0].get_xdata(orig=False)
        self.assertAlmostEqual(x[-1] - x[0], 95 / 96)

    def test_unsorted_dates_are_drawn_in_order(self):
        made = self.chart("d,n\n2026-02-01,2\n2026-01-01,1\n", type="line")
        self.assertEqual(list(made.axes.lines[0].get_ydata()), [1, 2])

    def test_a_pie_puts_small_parts_together(self):
        text = "a,b\n" + "\n".join(f"n{i},{i + 1}" for i in range(12))
        made = self.chart(text, type="pie")
        self.assertEqual(len(made.axes.patches), 8)
        sizes = [w.theta2 - w.theta1 for w in made.axes.patches]
        self.assertAlmostEqual(sum(sizes), 360, places=2)
        self.assertAlmostEqual(sizes[-1], 360 * 15 / 78, places=2)
        self.assertIn("Other (5)", made.axes.get_legend().get_texts()[-1].get_text())

    def test_highlight_greys_the_others(self):
        made = self.chart(SALES, columns="2024", highlight="2025")
        self.assertEqual(made.colours, [made.theme["rest"], made.theme["colours"][0]])
        made = self.chart("a,b\nx,1\ny,2\n", highlight="Y")
        self.assertEqual([colors.to_hex(p.get_facecolor()) for p in made.axes.patches], [made.theme["rest"], made.theme["colours"][0]])
        self.stops("setting.invalid", self.chart, SALES, highlight="West")

    def test_own_colours(self):
        made = self.chart(SALES, colors="#112233, red")
        self.assertEqual({colors.to_hex(p.get_facecolor()) for p in made.axes.patches}, {"#112233", "#ff0000"})
        self.stops("setting.invalid", self.chart, SALES, colors="nocolour")

    def test_how_numbers_are_written(self):
        for (value, unit, short), text in {(1234.5, "$", False): "$1,234.5", (-3, "kg", False): "\u22123 kg", (12300, "", True): "12.3K",
                                           (2.5e6, "€", True): "€2.5M", (40, "%", False): "40%", (0.001, "", False): "0"}.items():
            self.assertEqual(chart._amount(value, unit, short=short), text)

    def test_refuses_what_would_mislead(self):
        many = "a," + ",".join(f"s{i}" for i in range(9)) + "\nx" + ",1" * 9 + "\ny" + ",2" * 9
        for code, text, settings in (("table.too-many-series", many, {}), ("table.too-many-series", SALES, {"type": "pie"}),
                                     ("table.negative", "a,b\nx,-1\ny,2\n", {"type": "pie"}), ("table.negative", "a,b,c\nx,-1,2\n", {"stack": "sum"}),
                                     ("table.no-axis", SALES, {"type": "scatter"}), ("table.empty", "a,b\nx,0\n", {"type": "donut"}),
                                     ("table.too-long", "a,b\n" + "x,1\n" * 61, {"type": "column"})):
            with self.subTest(code, text=text[:20]):
                self.stops(code, self.chart, text, **settings)

    def test_names_a_letter_the_font_does_not_have(self):
        self.assertIn("東", self.stops("font.missing-letter", self.chart, "a,b\n東京,1\n"))

    def test_nothing_leaves_the_picture_or_lies_on_the_title(self):
        long = "Name that goes on and on without an end"
        text = "a,First series,Second series\n" + "\n".join(f"{long} {i},{i * 1000},{i * 900}" for i in range(1, 9))
        for kind in ("column", "bar", "line"):
            for width, height in ((960, 540), (480, 480)):
                with self.subTest(kind, width=width):
                    made = self.chart(text, type=kind, width=width, height=height, title="A title that needs more than one line " * 2, note="Source: a test")
                    title = made.figure._suptitle.get_window_extent()
                    legend = made.axes.get_legend().get_window_extent()
                    self.assertGreaterEqual(title.y0, legend.y1 - 1)
                    self.assertLessEqual(title.x1, width)
                    for label in [*made.axes.get_xticklabels(), *made.axes.get_yticklabels()]:
                        box = label.get_window_extent()
                        if label.get_text() and box.width:
                            self.assertGreaterEqual(box.x0, -1)
                            self.assertGreaterEqual(box.y0, -1)

    def test_every_type_in_both_themes(self):
        text = "Year,Tea\n2001,3\n2002,5\n2003,4\n"
        for kind in ("column", "bar", "line", "area", "scatter", "pie", "donut"):
            for theme in ("light", "dark"):
                with self.subTest(kind, theme=theme):
                    svg, props = self.write(text, type=kind, theme=theme)
                    self.assertEqual(props["type"], kind)
                    ET.fromstring(svg)
                    self.assertIn(chart.THEMES[theme]["paper"], svg)

    def test_size_letters_and_background(self):
        svg, _ = self.write(SALES, width=800, height=400, title="$5 & <b>more</b>")
        root = ET.fromstring(svg)
        self.assertEqual((root.get("width"), root.get("height")), ("800", "400"))
        self.assertEqual([float(n) for n in root.get("viewBox").split()], [0, 0, 800, 400])
        self.assertFalse(list(root.iter("{http://www.w3.org/2000/svg}text")))
        self.assertIn("$5 &amp; &lt;b&gt;more&lt;/b&gt;", svg)
        clear, _ = self.write(SALES, background="transparent")
        self.assertNotIn("fill: #ffffff", clear)

    def test_the_same_table_gives_the_same_file(self):
        self.assertEqual(self.write(SALES, title="Sales"), self.write(SALES, title="Sales"))


class ProtocolTests(Files):
    def test_speaks_the_protocol(self):
        requests = [{"id": 1, "method": "describe"}, {"id": 2, "method": "sing"},
                    {"id": 3, "method": "invoke", "params": {"capability": "design.chart.from-table@1", "settings": {"title": "Sales"},
                                                             "inputs": {"table": {"path": self.file(SALES)}}, "output_dir": self.folder}},
                    {"id": 4, "method": "invoke", "params": {"capability": "design.chart.from-table@1", "settings": {"type": "pie"},
                                                             "inputs": {"table": {"path": self.file(SALES)}}, "output_dir": self.folder}}]
        done = subprocess.run([sys.executable, "-I", os.path.join(SRC, "adapter.py")], input="\n".join(map(json.dumps, requests)),
                              capture_output=True, text=True, encoding="utf-8")
        answers = [json.loads(line) for line in done.stdout.splitlines()]
        self.assertEqual(answers[0]["result"]["bindings"], ["design.chart.from-table@1"])
        self.assertEqual(answers[1]["error"]["data"]["code"], "protocol.unknown-method")
        self.assertTrue(os.path.isfile(answers[2]["result"]["outputs"]["vector"]["path"]))
        self.assertEqual(answers[3]["error"]["data"]["code"], "table.too-many-series")


if __name__ == "__main__":
    unittest.main()
